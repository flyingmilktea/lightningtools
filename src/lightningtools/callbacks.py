import csv
from collections import defaultdict
from collections.abc import Iterable
from itertools import accumulate
from pathlib import Path

import numpy as np
import torch
from lightning.pytorch.callbacks import Callback

from lightningtools.utils import count_batches, rgetattr, rsetattr


class WarmerScheduler(Callback):
    """Raises an attribute of the module from 0 to 1. Steps are training batches."""

    def __init__(self, attribute: str, warmup_steps: int, start_step: int = 0):
        super().__init__()
        self.attribute = attribute
        self.start_step = start_step
        self.warmup_steps = warmup_steps

    def on_train_batch_end(self, trainer, pl_module, *args, **kwargs):
        # for the next batch
        new_val = self.get_value(count_batches(trainer) + 1)
        rsetattr(pl_module, self.attribute, new_val)
        pl_module.log(f"warmer/{self.attribute}", new_val, on_step=True)

    def get_value(self, step: int) -> float:
        val = (step - self.start_step) / self.warmup_steps
        return min(max(val, 0), 1)


class DynamicWarmerScheduler(Callback):
    MODES = ("increase_when_above", "increase_when_below")

    def __init__(
        self,
        attribute: str,
        monitor: str,
        increase_rate: float,
        decay_rate: float,
        threshold: float,
        init_value: float,
        start_step: int = 0,
        max_value: float | None = None,
        mode: str = "increase_when_above",
    ):
        super().__init__()
        self.attribute = attribute
        self.monitor = monitor
        self.start_step = start_step
        self.increase_rate = increase_rate
        self.decay_rate = decay_rate
        self.threshold = threshold
        self.init_value = init_value
        self.max_value = max_value
        if mode not in self.MODES:
            raise ValueError(f"{mode} is not a mode in {self.MODES}")
        self.mode = mode

    def on_train_batch_end(self, trainer, pl_module, *args, **kwargs):
        logs = trainer.callback_metrics
        new_val = self.get_value(
            rgetattr(pl_module, self.attribute),
            logs.get(self.monitor),
            count_batches(trainer) + 1,
        )
        rsetattr(pl_module, self.attribute, new_val)
        pl_module.log(f"warmer/{self.attribute}", new_val, on_step=True)

    def should_decay(self, monitor_val):
        if self.mode == "increase_when_above":
            return monitor_val < self.threshold
        return monitor_val > self.threshold

    def get_value(self, old_val, monitor_val, step):
        if step < self.start_step:
            return 0
        if monitor_val is None:
            return old_val
        if old_val == 0:
            return self.init_value
        if self.should_decay(monitor_val):
            val = old_val * self.decay_rate
        else:
            val = old_val * self.increase_rate
        if self.max_value is not None:
            val = min(val, self.max_value)
        val = max(val, self.init_value)
        return val

    @property
    def state_key(self):
        return f"warmer/{self.attribute}"

    def setup(self, trainer, pl_module, stage):
        # state_dict has no access to the module
        self.pl_module = pl_module

    def state_dict(self):
        return {"val": rgetattr(self.pl_module, self.attribute)}

    def load_state_dict(self, state_dict):
        rsetattr(self.pl_module, self.attribute, state_dict["val"])

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        if self.state_key in checkpoint.get("callbacks", {}):
            return
        # checkpoints written before state_dict was used keep it at the top level
        state = checkpoint.get(self.state_key, {})
        rsetattr(pl_module, self.attribute, state.get("val", self.init_value))


class SwitchDataLoaderScheduler(Callback):
    def __init__(self, max_epoch_each_phase: Iterable[int]):
        super().__init__()
        self.max_epoch_each_phase = list(
            accumulate(max_epoch_each_phase)
        )  # epoch at which each phase ends, [1,4,6] -> [1,5,11]

    def on_train_epoch_start(self, trainer, pl_module):
        # in the last epoch of a phase, since the next one makes its loader before this hook
        for i, e in enumerate(self.max_epoch_each_phase):
            if trainer.current_epoch == e - 1:
                trainer.datamodule.set_phase(i + 1)


class OutlierDetector(Callback):
    def __init__(
        self,
        dirpath: str | Path,
        log_key: str,
        start_step: int = 10000,
        stats_momentum: float = 0.992,
        score_momentum: float = 0.5,
        sd_threshold: float = 4,
    ):
        super().__init__()
        self.loss_mean_logs = defaultdict(lambda: 0)
        self.loss_sd_logs = defaultdict(lambda: 1)
        self.outlier_logs = defaultdict(dict)
        self.dirpath = Path(dirpath)
        self.dirpath.mkdir(exist_ok=True, parents=True)
        self.log_key = log_key
        self.start_step = start_step
        self.score_momentum = score_momentum
        self.stats_momentum = stats_momentum
        self.sd_threshold = sd_threshold

    @property
    def state_key(self):
        # detectors with different folders keep separate state
        return self._generate_state_key(dirpath=str(self.dirpath))

    def state_dict(self):
        return {
            "loss_mean": {k: float(v) for k, v in self.loss_mean_logs.items()},
            "loss_sd": {k: float(v) for k, v in self.loss_sd_logs.items()},
            "outliers": {k: dict(v) for k, v in self.outlier_logs.items()},
        }

    def load_state_dict(self, state_dict):
        self.loss_mean_logs.update(state_dict["loss_mean"])
        self.loss_sd_logs.update(state_dict["loss_sd"])
        self.outlier_logs.update(state_dict["outliers"])

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, *args, **kwargs):
        if not outputs:
            return
        outputs = outputs["loss_dict"]
        self.find_and_log_outliers(trainer, outputs, batch)

    @torch.no_grad()
    def on_validation_batch_end(
        self, trainer, pl_module, outputs, batch, *args, **kwargs
    ):
        if not outputs:
            return
        outputs = outputs["loss_dict"]
        self.find_and_log_outliers(trainer, outputs, batch)

    def find_and_log_outliers(self, trainer, outputs, batch):
        for loss_name, loss in outputs.items():
            if len(loss.shape) == 0 or len(loss) == 1:
                continue
            if count_batches(trainer) >= self.start_step:
                z_score = self.get_z_score(loss_name, loss)
                self.log_outliers(loss_name, loss, z_score, batch)
            self.update_stats(loss_name, loss)

    def on_validation_epoch_end(self, trainer, pl_module):
        # each process only sees its own part of the data
        suffix = f"_rank{trainer.global_rank}" if trainer.world_size > 1 else ""
        self.flush_logs(suffix)

    def get_z_score(self, loss_name, loss):
        z_score = (loss - self.loss_mean_logs[loss_name]) / self.loss_sd_logs[loss_name]
        return z_score

    def log_outliers(self, loss_name, loss, z_score, batch):
        for i, data_key in enumerate(batch[self.log_key]):
            if not z_score[i] > self.sd_threshold:
                continue
            outlier_record = self.get_record(loss_name, z_score[i], data_key)
            self.outlier_logs[loss_name][data_key] = outlier_record

    def get_record(self, loss_name, z_score, data_key):
        if data_key in self.outlier_logs[loss_name]:
            prev_record = self.outlier_logs[loss_name][data_key]
            count = prev_record["count"] + 1
            prev_z_score = prev_record["average_z_score"]
            average_z_score = self.moving_average(
                prev_z_score, z_score, self.score_momentum
            )
        else:
            count = 1
            average_z_score = z_score
        return {
            "name": data_key,
            "outlier_score": float(np.log(count + 1)) * average_z_score.item(),
            "average_z_score": average_z_score.item(),
            "count": count,
        }

    def moving_average(self, old_val, new_val, momentum):
        return old_val * momentum + new_val * (1 - momentum)

    def update_stats(self, loss_name, loss):
        sd, mean = torch.std_mean(loss, unbiased=True)
        self.loss_mean_logs[loss_name] = self.moving_average(
            self.loss_mean_logs[loss_name], mean, self.stats_momentum
        )
        self.loss_sd_logs[loss_name] = self.moving_average(
            self.loss_sd_logs[loss_name], sd, self.stats_momentum
        )

    def flush_logs(self, suffix=""):
        for loss_name, outliers in self.outlier_logs.items():
            if not outliers:
                continue
            name = loss_name.replace("/", "_")
            fpath = self.dirpath / f"{name}_outliers{suffix}.tsv"
            with open(fpath, "w", encoding="utf8", newline="") as output_file:
                rows = sorted(
                    outliers.values(),
                    key=lambda row: row["outlier_score"],
                    reverse=True,
                )
                fc = csv.DictWriter(
                    output_file,
                    fieldnames=rows[0].keys(),
                    delimiter="\t",
                )
                fc.writeheader()
                fc.writerows(rows)
