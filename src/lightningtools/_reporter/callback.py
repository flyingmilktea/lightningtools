"""Connects the reporter to lightning, for any LightningModule."""

import lightning as L
from loguru import logger

from lightningtools import reporter
from lightningtools._reporter import TRAIN, Run, Writer, usable_step
from lightningtools.utils import count_batches


class LightningWriter(Writer):
    handles_scalars = True

    def __init__(self, trainer, pl_module):
        self.trainer = trainer
        self.pl_module = pl_module
        self.warned = False

    def write_scalars(self, values, step, **options):
        run = reporter.active
        training = run is None or run.split == TRAIN
        self.pl_module.log_dict(
            values,
            **{"sync_dist": True, "on_step": training, "on_epoch": not training}
            | options,
        )

    def write_media(self, name, value, step):
        if not self.trainer.is_global_zero:
            return
        experiments = [
            logger.experiment
            for logger in self.trainer.loggers
            if callable(getattr(logger.experiment, "log", None))
        ]
        if not experiments and not self.warned:
            self.warned = True
            logger.warning(f"{name} is not logged, since no logger supports media.")
        for experiment in experiments:
            # commit=False, since lightning ends the step of wandb when it logs scalars
            experiment.log(
                {name: value}, step=usable_step(experiment, step), commit=False
            )


class ReporterCallback(L.Callback):
    """Activates the reporter while the trainer runs. BaseLightningModule adds it itself."""

    def setup(self, trainer, pl_module, stage):
        # if optimizers take turns on batches, log a full turn to cover all of them
        # other lightning modules do not have these
        turns = len(getattr(pl_module, "optimizer_order", [None]))
        if getattr(pl_module, "same_batch", False):
            turns = 1
        reporter.active = Run(
            LightningWriter(trainer, pl_module),
            reporter.write_fns,
            log_every=max(trainer.log_every_n_steps, 1),
            turns=turns,
        )

    def close(self):
        reporter.active = None
        reporter.paused = False

    def teardown(self, *args, **kwargs):
        self.close()

    def on_exception(self, *args, **kwargs):
        self.close()

    def on_sanity_check_start(self, *args, **kwargs):
        reporter.paused = True

    def on_sanity_check_end(self, *args, **kwargs):
        reporter.paused = False

    def start_batch(self, trainer, split, first=None):
        run = reporter.active
        if run is None:
            return
        run.set_step(count_batches(trainer), split)
        if first is not None:
            run.first_batch = first

    def end_batch(self):
        if reporter.active is not None:
            reporter.active.flush_delayed()

    def on_train_start(self, trainer, pl_module):
        self.start_batch(trainer, TRAIN)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.start_batch(trainer, TRAIN)

    def on_train_batch_end(self, *args, **kwargs):
        self.end_batch()

    def on_validation_epoch_start(self, trainer, pl_module):
        self.start_batch(trainer, "valid")

    def on_validation_batch_start(
        self, trainer, pl_module, batch, batch_idx, dataloader_idx=0
    ):
        self.start_batch(trainer, "valid", batch_idx == 0 and dataloader_idx == 0)

    def on_validation_batch_end(self, *args, **kwargs):
        self.end_batch()

    def on_test_epoch_start(self, trainer, pl_module):
        self.start_batch(trainer, "test")

    def on_test_batch_start(
        self, trainer, pl_module, batch, batch_idx, dataloader_idx=0
    ):
        self.start_batch(trainer, "test", batch_idx == 0 and dataloader_idx == 0)

    def on_test_batch_end(self, *args, **kwargs):
        self.end_batch()
