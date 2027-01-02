import lightningtools._train_extra  # noqa: F401

# isort: split
import traceback
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import lightning as L
import munch
import torch
from loguru import logger
from torch.optim.lr_scheduler import ReduceLROnPlateau

from lightningtools import ReporterCallback, reporter
from lightningtools._notes import add_note
from lightningtools.binding import suggest
from lightningtools.config import expand_shortcuts, get_members, make_plan
from lightningtools.flops import CountFlops
from lightningtools.pipeline import (
    TOTAL,
    LossSet,
    OverwriteWarnings,
    Pipeline,
    check_batch,
)
from lightningtools.progress import TRAIN_SECTIONS, ConsoleResults
from lightningtools.utils import count_batches, detach_any

DEFAULT_MONITOR = "valid/loss"


class BaseLightningModule(L.LightningModule):
    def __init__(
        self,
        model: torch.nn.Module | Mapping[str, Any],
        *,
        inputs: Mapping[str, str] | None = None,
        output: str | None = None,
        sampler: Callable[..., Any] | None = None,
        pipeline: Iterable[Mapping[str, Any]] | None = None,
        inference: Iterable[Mapping[str, Any]] | None = None,
        loss: Mapping[str, Any] | None = None,
        metrics: Mapping[str, Any] | None = None,
        optimizer: Callable[..., Any] | None = None,
        scheduler: Callable[..., Any] | None = None,
        scheduler_interval: str | None = None,
        scheduler_monitor: str | None = None,
        optimizers: Mapping[str, Any] | None = None,
        gradient_clip_val: float | None = None,
        accumulate_grad_batches: int = 1,
        same_batch: bool = True,
        raise_eval_errors: bool = False,
        print_results: bool = False,
        compile: bool | Iterable[str] | Mapping[str, Any] = False,
    ):
        """
        model is a module, or a dict of modules by name. Instead of a module, it can be a
        dict with modules and methods that use them.

        pipeline has the nodes of training in order, each with module (or fn for a plain
        function), inputs and output. A single module only needs inputs and output.
        inference is the same for inference, and defaults to pipeline. sampler is a loop
        around the model in inference, see lightningtools.samplers.

        loss and metrics map names to functions. optimizer is a function from parameters
        to an optimizer, and scheduler from an optimizer to a scheduler.
        scheduler_interval says whether it is updated on every step or epoch.
        ReduceLROnPlateau follows scheduler_monitor instead, by default valid/loss.

        optimizers replaces pipeline, loss, optimizer and scheduler when there are
        several, with one of each by name. All of them run on every batch, or take turns
        on batches if same_batch is false. Validation uses the first one.

        gradient_clip_val limits the norm of gradients, for each optimizer. Those in
        optimizers can have one of their own. The norm before that is always logged.

        accumulate_grad_batches is the number of batches to average gradients over before
        each step of an optimizer, counted for each optimizer. The last step of an epoch
        can have fewer.

        raise_eval_errors stops training when inference or log_eval fails in validation,
        instead of only logging the error.

        print_results prints a line with the results of each validation.

        compile runs modules through torch.compile in training. True is for all of them,
        otherwise a list of names, or a dict from names to arguments of torch.compile.
        """
        super().__init__()
        entries, optimizers, inference = expand_shortcuts(
            model,
            single={
                "pipeline": pipeline,
                "loss": loss,
                "optimizer": optimizer,
                "scheduler": scheduler,
                "scheduler_interval": scheduler_interval,
                "scheduler_monitor": scheduler_monitor,
            },
            shortcut={"inputs": inputs, "output": output, "sampler": sampler},
            optimizers=optimizers,
            inference=inference,
        )
        plan = make_plan(entries, optimizers, inference, metrics)

        self.automatic_optimization = False
        self.gradient_clip_val = gradient_clip_val
        if not isinstance(accumulate_grad_batches, int) or accumulate_grad_batches < 1:
            raise ValueError(
                "accumulate_grad_batches is a number of batches from 1, not "
                f"`{accumulate_grad_batches}`."
            )
        self.accumulate_grad_batches = accumulate_grad_batches
        # gradients by name of optimizer, between two steps. Not left in the parameters,
        # where the losses of other optimizers would add to them
        self.accumulated: dict[str, list[torch.Tensor | None]] = {}
        self.same_batch = same_batch
        self.raise_eval_errors = raise_eval_errors
        self.print_results = print_results
        # names of optimizers in the order they take turns, repeated if set to
        self.optimizer_order: list[str] = plan.order
        self.optimizer_configs = plan.optimizers
        self.losses = plan.losses
        self.metrics = plan.metrics
        self.pipelines = plan.pipelines
        self.inference_pipeline = plan.inference
        self.warnings = OverwriteWarnings()
        # names of metrics that ReduceLROnPlateau follows, for those stepped here
        self.scheduler_monitors: dict[ReduceLROnPlateau, str] = {}
        self.model_entries = plan.model
        self.model_members = get_members(plan)
        self.module_names = list(plan.modules)
        for name, module in plan.modules.items():
            if hasattr(BaseLightningModule, name) or name in vars(self):
                raise ValueError(f"{name} is used by lightning, rename that module.")
            setattr(self, name, module)
        self.compile_options = self.find_compiled(compile)
        self.param_groups = plan.param_groups

    def load_state_dict(self, state_dict, strict=True, assign=False):
        self.loaded_names = set(state_dict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def set_config(self, config):
        self.config = munch.munchify(config)

    def find_compiled(self, names: Any) -> dict[str, dict[str, Any]]:
        """Arguments of torch.compile for each module to compile."""
        if isinstance(names, bool) or names is None:
            names = self.model_members if names else []
            return {k: {} for name in names for k in self.model_members[name]}
        elif isinstance(names, str):
            names = [names]
        if unknown := sorted(set(names) - set(self.model_members)):
            raise ValueError(
                f"{unknown} in compile are not in `model`, pick from {[*self.model_members]}."
            )
        options = names if isinstance(names, Mapping) else {}
        return {
            k: dict(options.get(name) or {})
            for name in names
            for k in self.model_members[name]
        }

    def on_fit_start(self):
        self.accumulated = {}
        if (
            self.accumulate_grad_batches > 1
            and len(set(self.optimizer_order)) > 1
            and self.trainer.precision == "16-mixed"
        ):
            raise ValueError(
                "accumulate_grad_batches does not work with 16-mixed and several "
                "optimizers, since a step of one changes the loss scale of the others. "
                "Use bf16-mixed."
            )
        # not earlier, since compiled modules can neither be exported nor copied
        for name, options in self.compile_options.items():
            # in place, which keeps the names of weights
            getattr(self, name).compile(**options)

    def pipeline_modules(self):
        return {k: getattr(self, k) for k in self.module_names}

    def get_inference_pipeline(self) -> Pipeline:
        """It is None with several optimizers, if the config does not have one."""
        if self.inference_pipeline is None:
            raise ValueError(
                "set `inference` in the config, a list of nodes like `pipeline`. Each "
                "optimizer has its own pipeline, so it is not clear which one to use."
            )
        return self.inference_pipeline

    def count_batches(self) -> int:
        return 0 if self._trainer is None else count_batches(self.trainer)

    def forward(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        check_batch(batch)
        return self.get_inference_pipeline()(**batch, step=self.count_batches())

    def compute_loss(
        self,
        name: str,
        batch: dict[str, Any],
        optimizer_idx: int | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None:
        """For the optimizer with this name: output of its pipeline, its losses by name
        with their total as loss, and what to log. None if there is nothing to train on.
        """
        check_batch(batch)
        losses: Any = self.losses[name]
        # subclasses can replace it with a function
        if (
            optimizer_idx is not None
            and isinstance(losses, LossSet)
            and not losses.active(self.count_batches(), is_training=True)
        ):
            return None  # the pipeline would run for nothing
        pipeline: Any = self.pipelines[name]
        model_output = pipeline(
            **batch, optimizer_idx=optimizer_idx, step=self.count_batches()
        )
        values = batch | model_output
        context = {"step": self.count_batches(), "skipped": pipeline.skipped}
        loss_dict = losses(**values, **context, optimizer_idx=optimizer_idx)
        if len(loss_dict) == 0:
            return None
        total = sum(map(torch.mean, loss_dict.values()))
        if len(loss_dict) > 1:
            hint = "one of the losses is called too. Rename that loss."
            self.warnings.check("the total", [TOTAL], loss_dict, hint)
        loss_dict[TOTAL] = total
        logs = dict(loss_dict)
        if self.metrics is not None and name == self.optimizer_order[0]:
            with torch.no_grad():
                logs |= self.metrics(**values, **context)
        return model_output, loss_dict, {k: mean(v) for k, v in logs.items()}

    def training_step(self, batch, batch_idx):
        result = self.train_on(batch, batch_idx)
        if self.accumulated and self.trainer.is_last_batch:
            self.step_remaining(batch_idx)
        return result

    def train_on(self, batch, batch_idx):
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
                k: v
                for result in results.values()
                for k, v in result["loss_dict"].items()
            },
            "model_output": {
                k: v
                for result in results.values()
                for k, v in result["model_output"].items()
            },
            TOTAL: sum(result[TOTAL] for result in results.values()),
        }

    def name_losses(self, optimizer_name: str, losses: dict[str, Any]):
        """For callbacks. Several optimizers can have losses with the same name."""
        if len(set(self.optimizer_order)) == 1:
            return losses
        return {f"{optimizer_name}/{k}": v for k, v in losses.items()}

    def log_section(self, optimizer_name: str) -> str:
        """In front of the names of its values, so that wandb groups them."""
        is_only_one = len(set(self.optimizer_order)) == 1
        return "train" if is_only_one else f"train_{optimizer_name}"

    def optimizer_step_on(
        self, batch: dict[str, Any], batch_idx: int, optimizer_idx: int
    ) -> dict[str, Any] | None:
        result = self.backward_on(batch, batch_idx, optimizer_idx)
        # also when this batch had nothing to train on, the ones before it could
        turn = self.count_turns(batch_idx, optimizer_idx)
        if (turn + 1) % self.accumulate_grad_batches == 0:
            self.step_accumulated(batch_idx, optimizer_idx, turn)
        return result

    def backward_on(
        self, batch: dict[str, Any], batch_idx: int, optimizer_idx: int
    ) -> dict[str, Any] | None:
        optimizer_name = self.optimizer_order[int(optimizer_idx)]
        result = self.compute_loss(optimizer_name, batch, optimizer_idx)
        if result is None:
            return None
        model_output, loss_dict, logs = result
        total_loss: Any = loss_dict[TOTAL]

        if total_loss.requires_grad:
            opt = self.get_optimizer(optimizer_idx)
            if opt is None:
                # configure_optimizers returned None, to update weights in backward hooks
                if self.accumulate_grad_batches > 1:
                    raise ValueError(
                        "accumulate_grad_batches needs an optimizer, but "
                        "configure_optimizers returned None."
                    )
                self.manual_backward(total_loss)
            else:
                self.accumulate(opt, optimizer_name, total_loss, batch_idx)

        reporter.report_dict(
            {f"{self.log_section(optimizer_name)}/{k}": v for k, v in logs.items()}
        )
        return {
            "loss_dict": self.name_losses(optimizer_name, detach_any(loss_dict)),
            "model_output": detach_any(model_output),
            TOTAL: total_loss.detach(),
        }

    def accumulate(
        self, opt: Any, name: str, total_loss: torch.Tensor, batch_idx: int
    ) -> None:
        """Add gradients of this loss to those since the last step of the optimizer."""
        params = parameters_of(opt)
        if name in self.accumulated:
            opt.zero_grad()
            set_gradients(params, self.accumulated[name])
        else:
            trainer: Any = self.trainer
            for callback in trainer.callbacks:
                callback.on_before_zero_grad(trainer, self, opt.optimizer)
            self.on_before_zero_grad(opt.optimizer)
            self.optimizer_zero_grad(self.current_epoch, batch_idx, opt.optimizer)
        self.manual_backward(total_loss / self.accumulate_grad_batches)
        self.accumulated[name] = [param.grad for param in params]
        opt.zero_grad()

    def step_accumulated(self, batch_idx: int, optimizer_idx: int, turn: int) -> None:
        """turn is how often the optimizer was used before in this epoch."""
        grads = self.accumulated.pop(self.optimizer_order[optimizer_idx], None)
        if grads is None:
            return
        opt = self.get_optimizer(optimizer_idx)
        if self.clipped_step(
            opt, grads, batch_idx, self.optimizer_order[optimizer_idx]
        ):
            # free the memory until the next backward
            opt.zero_grad()
        self.step_lr_schedulers(
            "step", turn // self.accumulate_grad_batches, opt.optimizer
        )

    def step_remaining(self, batch_idx: int) -> None:
        """At the end of an epoch, with gradients of fewer batches than usual."""
        order = self.optimizer_order
        for idx, name in enumerate(order):
            if name in self.accumulated:
                rounds, rest = divmod(batch_idx + 1, len(order))
                if self.same_batch:
                    rounds, rest = batch_idx + 1, 0
                turns = rounds * order.count(name) + order[:rest].count(name)
                self.step_accumulated(batch_idx, idx, turns - 1)

    def clipped_step(
        self, opt: Any, grads: list[torch.Tensor | None], batch_idx: int, name: str
    ) -> bool:
        """Whether there was a step. Subclasses can skip it in their optimizer_step."""
        hook = self.on_before_optimizer_step
        own_hook = vars(self).get("on_before_optimizer_step")  # not of the class
        done = {"closure": False, "step": False}

        def closure():
            set_gradients(parameters_of(opt), grads)
            done["closure"] = True

        def hook_and_clip(optimizer):
            hook(optimizer)
            norm = gradient_norm(parameters_of(opt))
            reporter.report_dict({f"{self.log_section(name)}/grad_norm": norm})
            self.configure_gradient_clipping(optimizer, self.clip_val_of(name), "norm")
            done["step"] = True

        # not before the step, where gradients are still scaled up with 16-mixed. Not in a
        # method either, since subclasses that override the hook would turn off clipping
        self.on_before_optimizer_step: Any = hook_and_clip
        try:
            self.optimizer_step(self.current_epoch, batch_idx, opt, closure)
        finally:
            del self.on_before_optimizer_step
            if own_hook is not None:
                self.on_before_optimizer_step = own_hook
        if not done["closure"]:
            raise RuntimeError(
                f"optimizer_step of {type(self).__name__} did not use its "
                "optimizer_closure, which has the gradients. Pass it on with "
                "optimizer.step(closure=optimizer_closure), or call it to skip the step."
            )
        return done["step"]

    def clip_val_of(self, name: str) -> float | None:
        own = self.optimizer_configs[name].gradient_clip_val
        return self.gradient_clip_val if own is None else own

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
            params = [p for p in self.param_groups[name] if p.requires_grad]
            optimizer = call_factory(config.optimizer, params)
            result.append({"optimizer": optimizer})
            if config.scheduler is not None:
                scheduler = call_factory(config.scheduler, optimizer)
                if isinstance(scheduler, ReduceLROnPlateau):
                    monitor = config.scheduler_monitor or DEFAULT_MONITOR
                    self.scheduler_monitors[scheduler] = monitor
                elif config.scheduler_monitor is not None:
                    raise ValueError("scheduler_monitor is only for ReduceLROnPlateau.")
                elif config.scheduler_interval is None:
                    raise ValueError(
                        f"set scheduler_interval next to the scheduler of {name}. `step` "
                        "updates the learning rate after each training step, as most "
                        "warmups need, and `epoch` after each epoch."
                    )
                result[-1]["lr_scheduler"] = {
                    "scheduler": scheduler,
                    "interval": config.scheduler_interval or "epoch",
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
            is_trained_on = monitor.startswith(TRAIN_SECTIONS)
            if after_validation != (
                self.trainer.enable_validation and not is_trained_on
            ):
                continue
            if monitor in metrics:
                self.lr_scheduler_step(scheduler, metrics[monitor])
            elif metrics:
                match = suggest(monitor, metrics)
                hint = f" Did you mean `{match}`?" if match else ""
                raise ValueError(
                    f"ReduceLROnPlateau follows {monitor}, which is not one of "
                    f"{sorted(metrics)}. Set scheduler_monitor.{hint}"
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
        result = self.compute_loss(self.optimizer_order[0], batch)
        if result is None:
            return None
        model_output, loss_dict, logs = result
        reporter.report_dict({f"valid/{k}": v for k, v in logs.items()})
        is_overridden = (
            getattr(self.log_eval, "__func__", None) is not BaseLightningModule.log_eval
        )
        if is_overridden and batch_idx == 0:
            self.run_log_eval(batch, model_output)
        return {
            "loss_dict": self.name_losses(self.optimizer_order[0], loss_dict),
            "model_output": model_output,
            TOTAL: loss_dict[TOTAL],
        }

    def log_eval(
        self,
        batch: dict[str, Any],
        model_output: dict[str, Any],
        inference_output: Any,
    ) -> None:
        """Override this to report samples for the first batch of each validation.

        batch and model_output have the whole batch, with outputs of the validation
        pipeline. inference_output is what forward returns for only its first sample.
        Inference does not run if this is not overridden.
        """

    def run_log_eval(self, batch, model_output):
        try:
            with reporter.pause():
                model_inference_output = self.forward(first_sample(batch))
            self.log_eval(batch, model_output, model_inference_output)
        except Exception as e:  # by default, eval logging must not stop training
            if self.raise_eval_errors:
                raise
            traceback.print_exc()
            logger.error(e)

    def configure_callbacks(self):
        """Leaves out those the trainer has, since lightning warns about replacing them."""
        callbacks: list[Any] = [CountFlops(), ConsoleResults(self.print_results)]
        present = [] if self._trainer is None else self.trainer.callbacks  # ty: ignore
        if not any(isinstance(callback, ReporterCallback) for callback in present):
            callbacks.append(ReporterCallback())
        return callbacks

    def name_of_loss(self, batch_idx: int) -> str:
        """Name of the total loss of this batch in the progress bar."""
        order = self.optimizer_order
        if self.same_batch or len(set(order)) == 1:
            return "loss"
        return f"loss_{order[batch_idx % len(order)]}"


def call_factory(factory: Callable[..., Any], argument: Any) -> Any:
    try:
        return factory(argument)
    except Exception as error:
        if "'str' object is not callable" in str(error):
            add_note(
                error,
                "The config passes the name of a function as text. To pass the function, "
                "use {_target_: my_project.function, _partial_: true}.",
            )
        raise


def parameters_of(opt: Any) -> list[torch.nn.Parameter]:
    return [p for group in opt.param_groups for p in group["params"]]


def gradient_norm(params: Iterable[torch.nn.Parameter]) -> torch.Tensor:
    """As a tensor, since reading it would make the GPU finish its work on every step."""
    grads = [p.grad for p in params if p.grad is not None]
    grads = [x.coalesce().values() if x.is_sparse else x for x in grads]
    norms = [torch.linalg.vector_norm(x) for x in grads]
    if not norms:
        return torch.zeros(())
    return torch.linalg.vector_norm(torch.stack([x.to(norms[0]) for x in norms]))


def set_gradients(
    params: list[torch.nn.Parameter], grads: list[torch.Tensor | None]
) -> None:
    for param, grad in zip(params, grads):
        param.grad = grad


def first_sample(batch: Any) -> Any:
    """The first sample of a batch, also of lists and of nested batches."""
    if isinstance(batch, Mapping):
        return {k: first_sample(v) for k, v in batch.items()}
    return batch[:1] if isinstance(batch, (torch.Tensor, list)) else batch


def mean(value):
    # metrics can also be plain numbers, or counts
    return value.float().mean() if torch.is_tensor(value) else value
