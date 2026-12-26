"""Turns the config of a module into pipelines, losses and optimizers."""

import functools
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, TypeGuard

import torch
from hydra.utils import get_object
from loguru import logger

from lightningtools.binding import BoundCall
from lightningtools.pipeline import (
    INFERENCE,
    TOTAL,
    VALIDATION,
    Loss,
    LossSet,
    MetricSet,
    Node,
    Pipeline,
)

# used in the names of metrics when there is only one
OPTIMIZER_NAME = "main"
MODEL_NAME = "model"


@dataclass
class OptimizerConfig:
    """optimizer and scheduler are functions, from parameters and from the optimizer."""

    optimizer: Any = None
    scheduler: Any = None
    scheduler_interval: str = "epoch"
    scheduler_monitor: str | None = None  # only for ReduceLROnPlateau
    params: list | None = None  # names of modules, or None for everything


@dataclass
class Plan:
    """What BaseLightningModule runs. Losses and pipelines are by name of optimizer."""

    modules: dict[str, torch.nn.Module]
    pipelines: dict[str, Pipeline]
    losses: dict[str, LossSet]
    order: list[str]
    inference: Pipeline | None = None
    metrics: MetricSet | None = None
    optimizers: dict[str, OptimizerConfig] = field(default_factory=dict)
    param_group: Any = None
    buffers: dict[str, Any] = field(default_factory=dict)


def drop_null(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """null in a config removes an entry, since stages can only add or replace."""
    return {k: v for k, v in dict(config or {}).items() if v is not None}


def reject(condition: Any, message: str) -> None:
    if condition:
        raise ValueError(message)


def as_function(fn: Any) -> Callable[..., Any]:
    if isinstance(fn, str):
        fn = get_object(fn)
    reject(
        isinstance(fn, type) or not callable(fn), f"{fn} is not a function or module."
    )
    return fn


def make_node(item: Mapping[str, Any], modules: Mapping[str, torch.nn.Module]) -> Node:
    """A node calls a method of a module, forward by default, or else the function fn.
    With a module, fn can also be the path of a function that takes it as first argument.
    That is for modules of other libraries, which cannot get new methods.
    """
    item = drop_null(item)
    module, fn = item.pop("module", None), item.pop("fn", None)
    names = {k: item.pop(k) for k in ("inputs", "output") if k in item}
    if module is None:
        if fn is None:
            raise ValueError(f"pipeline node {item | names} needs `module` or `fn`.")
        fn = as_function(fn)
        name = getattr(fn, "__name__", type(fn).__name__)
        return Node(BoundCall(name, fn, **names), **item)
    if module not in modules:
        raise ValueError(f"{module} in a pipeline is not one of {sorted(modules)}.")
    target = modules[module]
    if callable(fn) or "." in (fn or ""):
        target = functools.partial(as_function(fn), target)
    elif fn is not None and fn != "forward":
        target = getattr(target, fn)
    return Node(BoundCall(module, target, **names), **item)


def make_named_call(
    name: str, item: Any, modules: dict[str, torch.nn.Module], prefix: str
) -> BoundCall:
    """item is a function, or has fn, inputs and output. If it is a module, it is added to
    modules, to move and save its weights.
    """
    if name == TOTAL:
        raise ValueError(f"{name} is the name of the total, rename that {prefix}.")
    item = drop_null(item) if isinstance(item, Mapping) else {"fn": item}
    fn = as_function(item.pop("fn"))
    if isinstance(fn, torch.nn.Module):
        modules[f"{prefix}_{name}"] = fn
    return BoundCall(f"{prefix} {name}", fn, default_output=name, **item)


def make_losses(
    config: Mapping[str, Any] | None,
    modules: dict[str, torch.nn.Module],
    prefix: str = "loss",
) -> list[Loss]:
    """Losses also take scale and start_step."""
    losses = []
    for name, item in drop_null(config).items():
        options = {}
        if isinstance(item, Mapping):
            item = drop_null(item)
            options = {k: item.pop(k) for k in ("scale", "start_step") if k in item}
        losses.append(Loss(make_named_call(name, item, modules, prefix), **options))
    return losses


def make_metrics(
    config: Mapping[str, Any] | None, modules: dict[str, torch.nn.Module]
) -> list[BoundCall]:
    metrics = []
    for name, item in drop_null(config).items():
        extra = {"scale", "start_step"} & set(item if isinstance(item, Mapping) else ())
        reject(extra, f"{sorted(extra)} of metric {name} are only for losses.")
        metrics.append(make_named_call(name, item, modules, "metric"))
    return metrics


def make_plan(
    model: torch.nn.Module | Mapping[str, torch.nn.Module | None],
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
) -> Plan:
    single = {
        "pipeline": pipeline,
        "loss": loss,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "scheduler_interval": scheduler_interval,
        "scheduler_monitor": scheduler_monitor,
    }
    shortcut = {"inputs": inputs, "output": output, "sampler": sampler}
    optimizers = drop_null(optimizers)
    if optimizers:
        extra = [k for k, v in (single | shortcut).items() if v is not None]
        reject(extra, f"{extra} cannot be combined with `optimizers`, set them there.")

    if isinstance(model, torch.nn.Module):
        modules = {MODEL_NAME: model}
        if pipeline is None and not optimizers:
            single["pipeline"] = [{"module": MODEL_NAME} | drop_null(shortcut)]
            if sampler is not None:
                reject(
                    inference, "set the sampler in `inference`, not next to the model."
                )
                inference = single["pipeline"]
                single["pipeline"] = [{**single["pipeline"][0], "sampler": None}]
            shortcut = {}
    else:
        modules = drop_null(model)
        wrong = [k for k, v in modules.items() if not isinstance(v, torch.nn.Module)]
        reject(wrong or not modules, f"model needs modules by name, check {wrong}.")
    extra = [k for k, v in shortcut.items() if v is not None]
    reject(extra, f"{extra} belong to the nodes of `pipeline` when it is used.")

    reserved = sorted({VALIDATION, INFERENCE} & set(optimizers))
    reject(reserved, f"{reserved} cannot be names of optimizers.")
    optimizers = optimizers or {OPTIMIZER_NAME: single}
    plan = Plan(modules=modules, pipelines={}, losses={}, order=[])
    params = dict(modules)  # without modules of losses
    for name, config in optimizers.items():
        config = drop_null(config)
        where = "" if name == OPTIMIZER_NAME else f"optimizers.{name}."
        for key in ("pipeline", "loss"):
            reject(not config.get(key), f"`{where}{key}` is missing or empty.")
        plan.order += [name] * config.pop("repeat", 1)
        plan.pipelines[name] = Pipeline(
            [make_node(item, params) for item in config.pop("pipeline")]
        )
        prefix = "loss" if len(optimizers) == 1 else f"loss_{name}"
        plan.losses[name] = LossSet(make_losses(config.pop("loss"), modules, prefix))
        plan.optimizers[name] = OptimizerConfig(**config)
    for training_pipeline in plan.pipelines.values():
        training_pipeline.optimizer_names = plan.order

    first = plan.order[0]
    plan.losses[VALIDATION] = LossSet(plan.losses[first].losses)
    plan.metrics = MetricSet(make_metrics(metrics, modules))
    names = {x.call.name.split(" ", 1)[1] for x in plan.losses[first].losses}
    clash = names & set(drop_null(metrics))
    reject(clash, f"{sorted(clash)} are both a loss and a metric, rename one.")

    if inference is not None:
        plan.inference = Pipeline([make_node(item, params) for item in inference])
    elif len(plan.pipelines) == 1:
        plan.inference = Pipeline(plan.pipelines[first].nodes)
    plan.param_group = group_parameters(plan, modules)
    return plan


def group_parameters(
    plan: Plan, modules: Mapping[str, torch.nn.Module]
) -> dict[str, list[torch.nn.Parameter]] | None:
    if len(plan.optimizers) == 1 and plan.optimizers[plan.order[0]].params is None:
        return None
    groups, used = {}, set()
    for name, config in plan.optimizers.items():
        reject(not config.params, f"`optimizers.{name}.params` needs names of modules.")
        names = list(config.params or [])
        unknown = set(names) - set(modules)
        reject(
            unknown,
            f"{sorted(unknown)} in params of {name} are not in {sorted(modules)}.",
        )
        used |= set(names)
        groups[name] = list(
            torch.nn.ModuleList([modules[k] for k in names]).parameters()
        )
    for name in sorted(set(modules) - used):
        if any(p.requires_grad for p in modules[name].parameters()):
            logger.warning(
                f"{name} is not trained, it is not in params of any optimizer."
            )
    return groups


def is_full_form(model: Any) -> TypeGuard[Mapping[str, Any]]:
    return isinstance(model, Mapping) and "modules" in model and "pipelines" in model


def make_plan_from_full_form(model, lossfuncs, order, train_stage) -> Plan:
    """The first config form, with modules, methods, pipelines and loss_sets by stage."""
    modules, methods, buffers = {}, {}, {}
    for name, item in model["modules"].items():
        modules.update(item["modules"])
        methods[name] = item["methods"]
        buffers.update(item.get("buffers", {}))

    def make_full_node(module, fn, **options):
        return Node(BoundCall(module, methods[module][fn]), **options)

    pipelines = {
        name: Pipeline([make_full_node(**item) for item in items], order)
        for name, items in model["pipelines"][train_stage].items()
    }
    losses = {}
    if lossfuncs is not None:
        functions = {
            name: Loss(BoundCall(f"loss {name}", item["loss_fn"]), item.get("scale", 1))
            for name, item in lossfuncs["loss_functions"].items()
        }
        losses = {
            name: LossSet([functions[x] for x in names], see_previous=True)
            for name, names in lossfuncs["loss_sets"][train_stage].items()
        }

    param_group: Any = None
    if "param_group" in model:
        param_group = {}
        for name, names in model["param_group"].items():
            group = torch.nn.ModuleDict()
            for x in names:
                group.update(model["modules"][x]["modules"])
            param_group[name] = list(group.parameters())
        grouped = {x for names in model["param_group"].values() for x in names}
        for name, item in model["modules"].items():
            if len(item["modules"]) and name not in grouped:
                logger.warning(f"{name} does not belong to any param groups.")
    return Plan(
        modules=modules,
        pipelines=pipelines,
        losses=losses,
        order=order,
        inference=Pipeline([make_full_node(**x) for x in model["inference_pipeline"]]),
        param_group=param_group,
        buffers=buffers,
    )
