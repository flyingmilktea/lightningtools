"""Builds and steps optimizers and schedulers. Lightning leaves that to the module under
manual optimization, which several optimizers need.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Any

import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau

from lightningtools import reporter
from lightningtools._notes import add_note
from lightningtools.binding import suggest
from lightningtools.config import OptimizerConfig
from lightningtools.progress import TRAIN_SECTIONS

if TYPE_CHECKING:
    from lightningtools.trainer import BaseLightningModule

DEFAULT_MONITOR = "valid/loss"


def make_optimizers(
    configs: Mapping[str, OptimizerConfig],
    param_groups: Mapping[str, Iterable[torch.nn.Parameter]],
    scheduler_monitors: dict[ReduceLROnPlateau, str],
) -> list[dict[str, Any]]:
    """In the form that configure_optimizers returns. Adds the metric that each
    ReduceLROnPlateau follows to scheduler_monitors.
    """
    result: list[Any] = []
    for name, config in configs.items():
        params = [p for p in param_groups[name] if p.requires_grad]
        optimizer = call_factory(config.optimizer, params)
        result.append({"optimizer": optimizer})
        if config.scheduler is not None:
            scheduler = call_factory(config.scheduler, optimizer)
            if isinstance(scheduler, ReduceLROnPlateau):
                monitor = config.scheduler_monitor or DEFAULT_MONITOR
                scheduler_monitors[scheduler] = monitor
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


def accumulate(
    module: BaseLightningModule,
    opt: Any,
    name: str,
    total_loss: torch.Tensor,
    batch_idx: int,
) -> None:
    """Add gradients of this loss to those since the last step of the optimizer."""
    params = parameters_of(opt)
    if name in module.accumulated:
        opt.zero_grad()
        set_gradients(params, module.accumulated[name])
    else:
        trainer: Any = module.trainer
        for callback in trainer.callbacks:
            callback.on_before_zero_grad(trainer, module, opt.optimizer)
        module.on_before_zero_grad(opt.optimizer)
        module.optimizer_zero_grad(module.current_epoch, batch_idx, opt.optimizer)
    module.manual_backward(total_loss / module.accumulate_grad_batches)
    module.accumulated[name] = [param.grad for param in params]
    opt.zero_grad()


def step_accumulated(
    module: BaseLightningModule, batch_idx: int, optimizer_idx: int, turn: int
) -> None:
    """turn is how often the optimizer was used before in this epoch."""
    name = module.optimizer_order[optimizer_idx]
    grads = module.accumulated.pop(name, None)
    if grads is None:
        return
    opt = module.get_optimizer(optimizer_idx)
    if clipped_step(module, opt, grads, batch_idx, name):
        # free the memory until the next backward
        opt.zero_grad()
    step_lr_schedulers(
        module, "step", turn // module.accumulate_grad_batches, opt.optimizer
    )


def step_remaining(module: BaseLightningModule, batch_idx: int) -> None:
    """At the end of an epoch, with gradients of fewer batches than usual."""
    order = module.optimizer_order
    for idx, name in enumerate(order):
        if name in module.accumulated:
            rounds, rest = divmod(batch_idx + 1, len(order))
            if module.same_batch:
                rounds, rest = batch_idx + 1, 0
            turns = rounds * order.count(name) + order[:rest].count(name)
            step_accumulated(module, batch_idx, idx, turns - 1)


def clipped_step(
    module: BaseLightningModule,
    opt: Any,
    grads: list[torch.Tensor | None],
    batch_idx: int,
    name: str,
) -> bool:
    """Step with these gradients, and limit their norm. Returns whether there was a step,
    since subclasses can skip it in their optimizer_step.
    """
    hook = module.on_before_optimizer_step
    own_hook = vars(module).get("on_before_optimizer_step")  # not of the class
    done = {"closure": False, "step": False}

    def closure():
        set_gradients(parameters_of(opt), grads)
        done["closure"] = True

    def hook_and_clip(optimizer):
        hook(optimizer)
        norm = gradient_norm(parameters_of(opt))
        reporter.report_dict({f"{module.log_section(name)}/grad_norm": norm})
        module.configure_gradient_clipping(optimizer, module.clip_val_of(name), "norm")
        done["step"] = True

    # not before the step, where gradients are still scaled up with 16-mixed. Not in a
    # method either, since subclasses that override the hook would turn off clipping
    module.on_before_optimizer_step = hook_and_clip
    try:
        module.optimizer_step(module.current_epoch, batch_idx, opt, closure)
    finally:
        del module.on_before_optimizer_step
        if own_hook is not None:
            module.on_before_optimizer_step = own_hook
    if not done["closure"]:
        raise RuntimeError(
            f"optimizer_step of {type(module).__name__} did not use its "
            "optimizer_closure, which has the gradients. Pass it on with "
            "optimizer.step(closure=optimizer_closure), or call it to skip the step."
        )
    return done["step"]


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


def step_plateau_schedulers(
    module: BaseLightningModule, after_validation: bool
) -> None:
    """Whenever the metric they follow has a new value. Lightning discards the monitor
    set in configure_optimizers, so subclasses that override it either add the scheduler
    to scheduler_monitors or step it themselves.
    """
    metrics = module.trainer.callback_metrics
    for config in module.trainer.lr_scheduler_configs:
        scheduler: Any = config.scheduler
        monitor = module.scheduler_monitors.get(scheduler)
        if monitor is None:
            continue
        is_trained_on = monitor.startswith(TRAIN_SECTIONS)
        if after_validation != (module.trainer.enable_validation and not is_trained_on):
            continue
        if monitor in metrics:
            module.lr_scheduler_step(scheduler, metrics[monitor])
        elif metrics:
            match = suggest(monitor, metrics)
            hint = f" Did you mean `{match}`?" if match else ""
            raise ValueError(
                f"ReduceLROnPlateau follows {monitor}, which is not one of "
                f"{sorted(metrics)}. Set scheduler_monitor.{hint}"
            )


def step_lr_schedulers(
    module: BaseLightningModule,
    interval: str,
    current_idx: int,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Lightning leaves schedulers to the user under manual optimization.
    Follows the interval and frequency set in configure_optimizers.
    """
    for config in module.trainer.lr_scheduler_configs:
        if config.interval != interval or (current_idx + 1) % config.frequency:
            continue
        if optimizer is not None and config.scheduler.optimizer is not optimizer:
            continue
        if isinstance(config.scheduler, ReduceLROnPlateau):
            continue
        module.lr_scheduler_step(config.scheduler, None)
