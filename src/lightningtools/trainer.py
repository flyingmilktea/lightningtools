import lightningtools._train_extra  # noqa: F401

# isort: split
import traceback
import warnings
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import lightning as L
import munch
import torch
from lightning.pytorch.callbacks import RichModelSummary
from loguru import logger
from torch.optim.lr_scheduler import ReduceLROnPlateau

from lightningtools import ReporterCallback, reporter
from lightningtools.config import (
    OptimizerConfig,
    is_full_form,
    make_plan,
    make_plan_from_full_form,
)
from lightningtools.pipeline import (
    INFERENCE,
    TOTAL,
    VALIDATION,
    OverwriteWarnings,
    Pipeline,
    check_batch,
)
from lightningtools.progress import ConsoleResults
from lightningtools.utils import detach_any

DEFAULT_MONITOR = "valid/loss"


class ParentReference:
    """Deprecated way for a module to reach the whole system as self.module()."""

    def __init__(self, parent):
        self.parent = parent

    def __call__(self):
        warnings.warn(
            "self.module() will be removed, pass values through the pipeline instead.",
            FutureWarning,
            stacklevel=2,
        )
        return self.parent


class BaseLightningModule(L.LightningModule):
    def __init__(
        self,
        model: torch.nn.Module | Mapping[str, Any],
        lossfuncs: Mapping[str, Any] | None = None,
        optimizer_order: Iterable[str] | None = None,
        train_stage: str = "default",
        gradient_clip_val: float | None = None,
        optimizer: Callable[..., Any] | None = None,
        inputs: Mapping[str, str] | None = None,
        output: str | None = None,
        loss: Mapping[str, Any] | None = None,
        sampler: Callable[..., Any] | None = None,
        *,
        pipeline: Iterable[Mapping[str, Any]] | None = None,
        inference: Iterable[Mapping[str, Any]] | None = None,
        metrics: Mapping[str, Any] | None = None,
        scheduler: Callable[..., Any] | None = None,
        scheduler_interval: str | None = None,
        scheduler_monitor: str | None = None,
        optimizers: Mapping[str, Any] | None = None,
        same_batch: bool = False,
        raise_eval_errors: bool = False,
        print_results: bool = False,
        compile: bool | Iterable[str] | Mapping[str, Any] = False,
    ):
        """
        model is a module, or a dict of modules by name.

        pipeline has the nodes of training in order, each with module (or fn for a plain
        function), inputs and output. A single module only needs inputs and output.
        inference is the same for inference, and defaults to pipeline.

        loss and metrics map names to functions. optimizer is a function from parameters
        to an optimizer, and scheduler from an optimizer to a scheduler.
        ReduceLROnPlateau follows scheduler_monitor, by default valid/loss.

        optimizers replaces pipeline, loss, optimizer and scheduler when there are
        several, with one of each by name. They take turns on batches, or all run on
        every batch with same_batch. Validation uses the first one.

        raise_eval_errors stops training when inference or log_eval fails in validation,
        instead of only logging the error.

        print_results prints a line with the results of each validation.

        compile runs modules through torch.compile in training. True is for all of them,
        otherwise a list of names, or a dict from names to arguments of torch.compile.

        lossfuncs, optimizer_order and train_stage belong to the old form of the config,
        which still works but will be removed.
        """
        super().__init__()
        new_form = {
            "inputs": inputs,
            "output": output,
            "sampler": sampler,
            "pipeline": pipeline,
            "inference": inference,
            "loss": loss,
            "metrics": metrics,
            "scheduler": scheduler,
            "scheduler_interval": scheduler_interval,
            "scheduler_monitor": scheduler_monitor,
            "optimizers": optimizers,
        }
        if is_full_form(model):
            if extra := [k for k, v in new_form.items() if v is not None]:
                raise ValueError(f"{extra} cannot be used with the old config form.")
            warnings.warn(
                "configs with modules, methods and loss_sets will stop working, see "
                "'Moving from the old config form' in the README.",
                FutureWarning,
                stacklevel=2,
            )
            order = optimizer_order
            if order is None:
                order = list(model["pipelines"][train_stage])
                if len(order) != 1:
                    raise ValueError(
                        f"optimizer_order is needed for pipelines {order}."
                    )
            plan = make_plan_from_full_form(model, lossfuncs, list(order), train_stage)
            if optimizer is not None:
                if len(plan.order) != 1:
                    raise ValueError("optimizer only supports a single optimizer.")
                plan.optimizers = {plan.order[0]: OptimizerConfig(optimizer)}
        else:
            if (
                lossfuncs is not None
                or optimizer_order is not None
                or train_stage != "default"
            ):
                raise ValueError(
                    "lossfuncs, optimizer_order and train_stage belong to the old config "
                    "form, use loss, optimizers and files in configs/stage."
                )
            plan = make_plan(model, optimizer=optimizer, **new_form)

        self.automatic_optimization = False
        self.gradient_clip_val = gradient_clip_val
        self.same_batch = same_batch
        self.raise_eval_errors = raise_eval_errors
        self.print_results = print_results
        # names of optimizers in the order they take turns, repeated if set to
        self.optimizer_order: list[str] = plan.order
        self.optimizer_configs = plan.optimizers
        self.losses = plan.losses
        self.metrics = plan.metrics
        self.pipelines: dict[str, Pipeline | None] = dict(plan.pipelines)
        self.pipelines[INFERENCE] = plan.inference
        self.warnings = OverwriteWarnings()
        # names of metrics that ReduceLROnPlateau follows, for those stepped here
        self.scheduler_monitors: dict[ReduceLROnPlateau, str] = {}
        self.module_names = list(plan.modules)
        for name, module in plan.modules.items():
            if hasattr(BaseLightningModule, name) or name in vars(self):
                raise ValueError(f"{name} is used by lightning, rename that module.")
            setattr(self, name, module)
            if is_full_form(model):
                vars(module)["module"] = ParentReference(self)
        for name, value in plan.buffers.items():
            if torch.is_tensor(value):
                self.register_buffer(name, value, persistent=False)
            else:
                setattr(self, name, value)
        self.compile_options = self.find_compiled(compile)
        self.param_group = plan.param_group or list(self.parameters())

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self.loaded_names = set(state_dict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def set_config(self, config):
        self.config = munch.munchify(config)

    def find_compiled(self, names: Any) -> dict[str, dict[str, Any]]:
        """Arguments of torch.compile for each module to compile."""
        if isinstance(names, bool) or names is None:
            names = self.module_names if names else []
        elif isinstance(names, str):
            names = [names]
        if unknown := sorted(set(names) - set(self.module_names)):
            raise ValueError(
                f"{unknown} in compile are not modules, pick from {self.module_names}."
            )
        options = names if isinstance(names, Mapping) else {}
        return {name: dict(options.get(name) or {}) for name in names}

    def on_fit_start(self):
        # not earlier, since compiled modules can neither be exported nor copied
        for name, options in self.compile_options.items():
            # in place, which keeps the names of weights
            getattr(self, name).compile(**options)

    def pipeline_modules(self):
        return {k: getattr(self, k) for k in self.module_names}

    @property
    def optimizer_idx_map(self) -> list[str]:
        """Former name of optimizer_order."""
        return self.optimizer_order

    @property
    def inference_pipeline(self) -> Pipeline:
        pipeline = self.pipelines[INFERENCE]
        if pipeline is None:
            raise ValueError(
                "set `inference` in the config, there are several pipelines."
            )
        return pipeline

    def forward(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        check_batch(batch)
        return self.inference_pipeline(**batch, step=self.global_step)

    def compute_loss(
        self,
        pipeline_name: str,
        loss_name: str,
        batch: dict[str, Any],
        optimizer_idx: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None:
        """Output of a pipeline, its losses by name with their total as loss, and what to
        log. None if there is nothing to train on.
        """
        check_batch(batch)
        pipeline: Any = self.pipelines[pipeline_name]
        model_output = pipeline(
            **batch, optimizer_idx=optimizer_idx, step=self.global_step
        )
        values = batch | model_output
        context = {"step": self.global_step, "skipped": pipeline.skipped}
        loss_dict = self.losses[loss_name](**values, **context)
        if len(loss_dict) == 0:
            return None
        total = sum(map(torch.mean, loss_dict.values()))
        if len(loss_dict) > 1:
            hint = "one of the losses is called too. Rename that loss."
            self.warnings.check("the total", [TOTAL], loss_dict, hint)
        loss_dict[TOTAL] = total
        logs = dict(loss_dict)
        if self.metrics is not None and pipeline_name == self.optimizer_order[0]:
            with torch.no_grad():
                logs |= self.metrics(**values, **context)
        return model_output, loss_dict, {k: mean(v) for k, v in logs.items()}

    def training_step(self, batch, batch_idx):
        order = self.optimizer_order
        if not self.same_batch:
            return self.optimizer_step_on(batch, batch_idx, batch_idx % len(order))
        results = {}
        for idx, name in enumerate(order):
            result = self.optimizer_step_on(batch, batch_idx, idx)
            if result is not None:
                results[name] = result
        if not results:
            return None
        return {
            "loss_dict": {
                f"{name}/{k}": v
                for name, result in results.items()
                for k, v in result["loss_dict"].items()
            },
            "model_output": {
                k: v
                for result in results.values()
                for k, v in result["model_output"].items()
            },
            TOTAL: sum(result[TOTAL] for result in results.values()),
        }

    def optimizer_step_on(
        self, batch: dict[str, Any], batch_idx: int, optimizer_idx: int
    ) -> dict[str, Any] | None:
        optimizer_name = self.optimizer_order[int(optimizer_idx)]
        if optimizer_name not in self.pipelines:
            return None
        result = self.compute_loss(optimizer_name, optimizer_name, batch, optimizer_idx)
        if result is None:
            return None
        model_output, loss_dict, logs = result
        total_loss: Any = loss_dict[TOTAL]

        if total_loss.requires_grad:
            opt = self.get_optimizer(optimizer_idx)
            if opt is None:
                # configure_optimizers returned None, to update weights in backward hooks
                self.manual_backward(total_loss)
            else:
                opt.zero_grad()
                self.manual_backward(total_loss)
                self.clip_gradients(
                    opt,
                    gradient_clip_val=self.gradient_clip_val,
                    gradient_clip_algorithm="norm",
                )
                opt.step()
                # free the memory until the next backward
                opt.zero_grad()
                self.step_lr_schedulers(
                    "step", self.count_turns(batch_idx, optimizer_idx), opt.optimizer
                )

        reporter.report_dict(
            {f"train_{optimizer_name}/{k}": v for k, v in logs.items()}
        )
        return {
            "loss_dict": detach_any(loss_dict),
            "model_output": detach_any(model_output),
            TOTAL: total_loss.detach(),
        }

    def get_optimizer(self, optimizer_idx: int) -> Any:
        optimizers = self.optimizers()
        if not isinstance(optimizers, list):
            return optimizers
        if not optimizers:
            return None
        order = self.optimizer_order
        if len(optimizers) == len(order):
            return optimizers[optimizer_idx]
        # names that take several turns have a single optimizer
        return optimizers[list(dict.fromkeys(order)).index(order[optimizer_idx])]

    def count_turns(self, batch_idx: int, optimizer_idx: int) -> int:
        """How often this optimizer was used before in this epoch."""
        order = self.optimizer_order
        name = order[optimizer_idx]
        rounds = batch_idx if self.same_batch else batch_idx // len(order)
        return rounds * order.count(name) + order[:optimizer_idx].count(name)

    def configure_optimizers(self):
        configs = {k: v for k, v in self.optimizer_configs.items() if v.optimizer}
        if len(configs) != len(set(self.optimizer_order)):
            missing = sorted(set(self.optimizer_order) - set(configs))
            raise ValueError(
                f"no optimizer is set for {missing}. Set it in the config or override "
                "configure_optimizers."
            )
        result: list[Any] = []
        for name, config in configs.items():
            params = self.param_group
            if isinstance(params, dict):
                params = params[name]
            optimizer = config.optimizer([p for p in params if p.requires_grad])
            result.append({"optimizer": optimizer})
            if config.scheduler is not None:
                scheduler = config.scheduler(optimizer)
                if isinstance(scheduler, ReduceLROnPlateau):
                    monitor = config.scheduler_monitor or DEFAULT_MONITOR
                    self.scheduler_monitors[scheduler] = monitor
                elif config.scheduler_monitor is not None:
                    raise ValueError("scheduler_monitor is only for ReduceLROnPlateau.")
                result[-1]["lr_scheduler"] = {
                    "scheduler": scheduler,
                    "interval": config.scheduler_interval,
                }
        return result

    def on_train_epoch_end(self):
        self.step_lr_schedulers("epoch", self.current_epoch)
        self.step_plateau_schedulers(after_validation=False)

    def on_validation_end(self):
        if self.trainer.state.fn == "fit" and not self.trainer.sanity_checking:
            self.step_plateau_schedulers(after_validation=True)

    def step_plateau_schedulers(self, after_validation: bool) -> None:
        """Whenever the metric they follow has a new value. Lightning discards the monitor
        set in configure_optimizers, so subclasses that override it either add the scheduler
        to scheduler_monitors or step it themselves.
        """
        metrics = self.trainer.callback_metrics
        for config in self.trainer.lr_scheduler_configs:
            scheduler: Any = config.scheduler
            monitor = self.scheduler_monitors.get(scheduler)
            if monitor is None:
                continue
            is_trained_on = monitor.startswith("train_")
            if after_validation != (
                self.trainer.enable_validation and not is_trained_on
            ):
                continue
            if monitor in metrics:
                self.lr_scheduler_step(scheduler, metrics[monitor])
            elif metrics:
                raise ValueError(
                    f"ReduceLROnPlateau follows {monitor}, which is not one of "
                    f"{sorted(metrics)}. Set scheduler_monitor."
                )

    def step_lr_schedulers(
        self,
        interval: str,
        current_idx: int,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        """Lightning leaves schedulers to the user under manual optimization.
        Follows the interval and frequency set in configure_optimizers.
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
        result = self.compute_loss(self.optimizer_order[0], VALIDATION, batch)
        if result is None:
            return None
        model_output, loss_dict, logs = result
        reporter.report_dict({f"valid/{k}": v for k, v in logs.items()})
        if hasattr(self, "log_eval") and batch_idx == 0:
            self.run_log_eval(batch, model_output)
        return {
            "loss_dict": loss_dict,
            "model_output": model_output,
            TOTAL: loss_dict[TOTAL],
        }

    def run_log_eval(self, batch, model_output):
        try:
            with reporter.pause():
                model_inference_output = self.forward(first_sample(batch))
            self.log_eval(  # ty: ignore
                batch, model_output, model_inference_output
            )
        except Exception as e:  # by default, eval logging must not stop training
            if self.raise_eval_errors:
                raise
            traceback.print_exc()
            logger.error(e)

    def configure_callbacks(self):
        return [
            RichModelSummary(max_depth=4),
            ReporterCallback(),
            ConsoleResults(self.print_results),
        ]

    def name_of_loss(self, batch_idx: int) -> str:
        """Name of the total loss of this batch in the progress bar."""
        order = self.optimizer_order
        if self.same_batch or len(set(order)) == 1:
            return "loss"
        return f"loss_{order[batch_idx % len(order)]}"


def first_sample(batch: Any) -> Any:
    """The first sample of a batch, also of lists and of nested batches."""
    if isinstance(batch, Mapping):
        return {k: first_sample(v) for k, v in batch.items()}
    return batch[:1] if isinstance(batch, (torch.Tensor, list)) else batch


def mean(value):
    # metrics can also be plain numbers, or counts
    return value.float().mean() if torch.is_tensor(value) else value


def __getattr__(name):
    # former place of these, imported on use since loading.py needs this module
    if name in ("build_module", "load_pretrained_module"):
        from lightningtools import loading

        return getattr(loading, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main():
    """Kept for scripts and python -m, see lightningtools.cli."""
    from lightningtools import cli

    cli.main()


if __name__ == "__main__":
    main()
