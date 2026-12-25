import traceback
from typing import Any

import lightning as L
import munch
import torch
from hydra.utils import get_class, instantiate
from lightning.pytorch.callbacks import RichModelSummary
from loguru import logger
from omegaconf import OmegaConf
from torch.optim.lr_scheduler import ReduceLROnPlateau

from lightningtools import reporter
from lightningtools.simple import expand_simple_config
from lightningtools.utils import build_loss, build_module_pipeline, detach_any


class BaseLightningModule(L.LightningModule):
    def __init__(
        self,
        model,
        lossfuncs=None,
        optimizer_order=None,
        train_stage="default",
        gradient_clip_val=None,
        optimizer=None,
        inputs=None,
        output=None,
        loss=None,
        sampler=None,
        raise_eval_errors=False,
    ):
        """Takes either the full form (model, lossfuncs, optimizer_order, train_stage),
        or the short form (model, loss, inputs, output, sampler) where model is a plain
        module.

        optimizer is a function from parameters to an optimizer. It replaces
        configure_optimizers when there is only one optimizer.

        raise_eval_errors stops training when inference or log_eval fails in validation,
        instead of only logging the error.
        """
        super().__init__()
        if isinstance(model, torch.nn.Module):
            if lossfuncs is not None or optimizer_order is not None:
                raise ValueError(
                    "lossfuncs and optimizer_order belong to the full config form, "
                    "use loss and optimizer with a plain model."
                )
            if train_stage != "default":
                raise ValueError("train_stage needs the full config form.")
            model, lossfuncs = expand_simple_config(
                model, loss, inputs, output, sampler
            )
            logger.info(
                f"expanded config: pipelines={model.pipelines}, "
                f"losses={lossfuncs.loss_sets}"
            )
        elif any(x is not None for x in (inputs, output, loss, sampler)):
            raise ValueError(
                "inputs, output, loss and sampler need a plain module as model."
            )

        if optimizer_order is None:
            optimizer_order = list(model.pipelines[train_stage])
            if len(optimizer_order) != 1:
                raise ValueError(
                    f"optimizer_order is needed to order pipelines {optimizer_order}."
                )
        if optimizer is not None and len(optimizer_order) != 1:
            raise ValueError(
                "optimizer only supports a single optimizer, "
                "override configure_optimizers instead."
            )
        self.optimizer_fn = optimizer
        self.automatic_optimization = False
        self.optimizer_idx_map: Any = optimizer_order
        self.gradient_clip_val = gradient_clip_val
        self.raise_eval_errors = raise_eval_errors
        if lossfuncs is not None:
            self.losses = build_loss(
                lossfuncs,
                train_stage,
            )
        # what lightningtools.export needs, start_step no longer matters after training
        self.inference_steps = [
            (
                item["module"],
                model.modules[item["module"]]["methods"][item["fn"]],
                item.get("sampler"),
            )
            for item in model.inference_pipeline
            if item.get("cond", True)
        ]
        model, self.pipelines, self.param_group, buffers = build_module_pipeline(
            model,
            self.optimizer_idx_map,
            train_stage,
        )

        self.module_names = list(model)
        for k, v in model.items():
            setattr(self, k, v)
            v.module = lambda: self

        for k, v in buffers.items():
            if torch.is_tensor(v):
                self.register_buffer(k, v, persistent=False)
            else:
                setattr(self, k, v)

    def set_config(self, config):
        self.config = munch.munchify(config)

    def pipeline_modules(self):
        return {k: getattr(self, k) for k in self.module_names}

    def forward(self, batch):
        return self.pipelines["inference"](**batch, step=self.global_step)

    def training_step(self, batch, batch_idx):
        optimizer_idx = batch_idx % len(self.optimizer_idx_map)
        stage_name = self.optimizer_idx_map[int(optimizer_idx)]
        if stage_name not in self.pipelines:
            return None
        model_output = self.pipelines[stage_name](
            **batch, optimizer_idx=optimizer_idx, step=self.global_step
        )
        if model_output is None:
            return None
        loss_dict = self.losses[stage_name](
            **(batch | model_output), step=self.global_step
        )
        if len(loss_dict) == 0:
            return None
        total_loss: Any = sum(map(torch.mean, loss_dict.values()))

        if total_loss.requires_grad:
            opt: Any = self.optimizers()
            if len(self.optimizer_idx_map) > 1:
                opt = opt[optimizer_idx]
            opt.zero_grad()

            self.manual_backward(total_loss)
            self.clip_gradients(
                opt,
                gradient_clip_val=self.gradient_clip_val,
                gradient_clip_algorithm="norm",
            )
            opt.step()
            self.step_lr_schedulers(
                "step", batch_idx // len(self.optimizer_idx_map), opt.optimizer
            )

        loss_dict["loss"] = total_loss
        reporter.report_dict(
            {f"train_{stage_name}/" + k: torch.mean(v) for k, v in loss_dict.items()}
        )
        loss_dict = {
            k: detach_any(v) if k != "loss" else v for k, v in loss_dict.items()
        }

        model_output = {k: detach_any(v) for k, v in model_output.items()}
        return {
            "loss_dict": loss_dict,
            "model_output": model_output,
            "loss": total_loss,
        }

    def configure_optimizers(self):
        if self.optimizer_fn is None:
            return super().configure_optimizers()
        params = self.parameters()
        if isinstance(self.param_group, dict):
            params = self.param_group[self.optimizer_idx_map[0]]
        return self.optimizer_fn([p for p in params if p.requires_grad])

    def on_train_epoch_end(self):
        self.step_lr_schedulers("epoch", self.current_epoch)

    def step_lr_schedulers(self, interval, current_idx, optimizer=None):
        """Lightning leaves schedulers to the user under manual optimization.
        Follows the interval and frequency set in configure_optimizers. ReduceLROnPlateau
        has to be stepped by the subclass, since lightning discards its monitor.
        """
        for config in self.trainer.lr_scheduler_configs:
            if config.interval != interval or (current_idx + 1) % config.frequency:
                continue
            if optimizer is not None and config.scheduler.optimizer is not optimizer:
                continue
            if isinstance(config.scheduler, ReduceLROnPlateau):
                continue
            self.lr_scheduler_step(config.scheduler, None)

    def validation_step(self, batch, batch_idx):
        model_output = self.pipelines[self.optimizer_idx_map[0]](
            **batch, step=self.global_step
        )
        if model_output is None:
            return None
        loss_dict = self.losses["val"](**(batch | model_output), step=self.global_step)
        if len(loss_dict) == 0:
            return None
        total_loss = sum(map(torch.mean, loss_dict.values()))
        loss_dict["loss"] = total_loss
        reporter.report_dict(
            {"valid/" + k: torch.mean(v) for k, v in loss_dict.items()}
        )

        if hasattr(self, "log_eval") and batch_idx == 0:
            first_data = {
                k: v[:1] if isinstance(v, torch.Tensor) else v for k, v in batch.items()
            }
            logging_disabled = reporter.logging_disabled
            try:
                reporter.logging_disabled = True
                try:
                    model_inference_output = self.forward(first_data)
                finally:
                    reporter.logging_disabled = logging_disabled
                if model_inference_output is not None:
                    self.log_eval(  # ty: ignore
                        batch, model_output, model_inference_output
                    )
            except Exception as e:  # by default, eval logging must not stop training
                if self.raise_eval_errors:
                    raise
                traceback.print_exc()
                logger.error(e)

        return {
            "loss_dict": loss_dict,
            "model_output": model_output,
            "loss": total_loss,
        }

    def configure_callbacks(self):
        return [RichModelSummary(max_depth=4)]


def load_pretrained_module(cfg, strict=False):
    """Build the module from config with weights, but no optimizer state, from last_ckpt.

    Without strict, weights that are missing on either side are only logged. Fails if none
    match, since that means training would start from scratch.
    """
    module_cls: Any = get_class(cfg.lightning_module["_target_"])
    params = {
        k: instantiate(v) if OmegaConf.is_config(v) else v
        for k, v in cfg.lightning_module.items()
        if k != "_target_"
    }
    module = module_cls.load_from_checkpoint(cfg.last_ckpt, **params, strict=strict)
    if not strict:
        report_loaded_weights(cfg.last_ckpt, module)
    return module


def report_loaded_weights(path, module):
    checkpoint = torch.load(path, map_location="meta", weights_only=True)
    saved, expected = set(checkpoint["state_dict"]), set(module.state_dict())
    matching = saved & expected
    if expected and not matching:
        raise ValueError(
            f"none of the {len(expected)} weights of the model are in {path}, "
            f"which has {sorted(saved)[:5]}..."
        )
    logger.info(f"loaded {len(matching)} of {len(expected)} weights from {path}")
    if expected - saved:
        logger.warning(f"not in the checkpoint: {sorted(expected - saved)}")
    if saved - expected:
        logger.warning(f"in the checkpoint but not used: {sorted(saved - expected)}")


def main():
    """Kept for scripts and python -m, see lightningtools.cli."""
    from lightningtools import cli

    cli.main()


if __name__ == "__main__":
    main()
