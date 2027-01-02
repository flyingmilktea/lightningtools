"""Turns the config of a module into pipelines, losses and optimizers."""

import inspect
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, fields
from typing import Any

import torch
from hydra.utils import get_object
from loguru import logger

from lightningtools.binding import BoundCall, suggest
from lightningtools.pipeline import (
    TOTAL,
    Loss,
    LossSet,
    MetricSet,
    Node,
    Pipeline,
    describe_sampler,
)

# names used when the config has only one optimizer or model
OPTIMIZER_NAME = "main"
MODEL_NAME = "model"


@dataclass
class OptimizerConfig:
    """optimizer is a function from parameters to an optimizer, and scheduler from an
    optimizer to a scheduler.
    """

    optimizer: Any = None
    scheduler: Any = None
    scheduler_interval: str | None = None  # step or epoch
    scheduler_monitor: str | None = None  # only for ReduceLROnPlateau
    params: list | None = None  # names of modules, or None for everything
    gradient_clip_val: float | None = None  # None for the one of all optimizers


# settings that are allowed in each kind of entry in the config
CALL_OPTIONS = {"fn", "inputs", "output"}
LOSS_ONLY_OPTIONS = {"scale", "start_step", "train_only", "val_only"}
LOSS_OPTIONS = CALL_OPTIONS | LOSS_ONLY_OPTIONS
NODE_OPTIONS = CALL_OPTIONS | {"module"} | set(inspect.signature(Node).parameters)
NODE_OPTIONS -= {"call"}
OPTIMIZER_OPTIONS = {x.name for x in fields(OptimizerConfig)}
OPTIMIZER_OPTIONS |= {"pipeline", "loss", "repeat"}


@dataclass
class Model:
    """The entries of `model`, which are modules or what a constructor returned: several
    modules, and methods that use them. All modules are together, by their own names.
    """

    modules: dict[str, torch.nn.Module] = field(default_factory=dict)
    # by name of entry
    members: dict[str, list[str]] = field(default_factory=dict)
    methods: dict[str, dict[str, Callable[..., Any]]] = field(default_factory=dict)


@dataclass
class Plan:
    """What BaseLightningModule runs. Losses and pipelines are by name of optimizer."""

    model: Model
    modules: dict[str, torch.nn.Module]
    pipelines: dict[str, Pipeline]
    losses: dict[str, LossSet]
    order: list[str]
    inference: Pipeline | None = None
    metrics: MetricSet | None = None
    optimizers: dict[str, OptimizerConfig] = field(default_factory=dict)
    param_groups: dict[str, list[torch.nn.Parameter]] = field(default_factory=dict)


def drop_null(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """null in a config removes an entry, since stages can only add or replace."""
    return {k: v for k, v in dict(config or {}).items() if v is not None}


def reject(condition: Any, message: str) -> None:
    if condition:
        raise ValueError(message)


def check_options(item: Iterable[str], allowed: Iterable[str], name: str) -> None:
    for key in item:
        if key not in allowed:
            match = suggest(str(key), allowed)
            hint = f"did you mean `{match}`?" if match else f"only {sorted(allowed)}."
            raise ValueError(f"{name} has no option `{key}`, {hint}")


def as_function(fn: Any) -> Callable[..., Any]:
    if isinstance(fn, str):
        fn = get_object(fn)
    reject(
        isinstance(fn, type) or not callable(fn), f"{fn} is not a function or module."
    )
    return fn


def is_constructed(item: Any) -> bool:
    return isinstance(item, Mapping) and isinstance(item.get("modules"), Mapping)


def read_model(entries: Mapping[str, Any]) -> Model:
    model = Model()
    for name, item in entries.items():
        modules = {name: item}
        if is_constructed(item):
            reject(
                "buffers" in item,
                f"`buffers` of {name} is not supported. Return frozen copies in "
                "`modules`, after calling requires_grad_(False) on them.",
            )
            check_options(item, {"modules", "methods"}, f"the result of {name}")
            modules = dict(item["modules"])
            model.methods[name] = dict(item.get("methods") or {})
        wrong = [k for k, v in modules.items() if not isinstance(v, torch.nn.Module)]
        reject(
            wrong,
            f"{wrong} in `model` have to be modules, or functions that return a dict "
            "with `modules` and `methods`.",
        )
        reject(
            clash := sorted(set(modules) & set(model.modules)),
            f"{clash} of {name} are also modules of another entry, rename them.",
        )
        model.modules |= modules
        model.members[name] = list(modules)
    return model


def find_method(model: Model, name: str, fn: str) -> Callable[..., Any]:
    if name not in model.methods:
        module = model.modules[name]
        return module if fn == "forward" else getattr(module, fn)
    methods = model.methods[name]
    if fn not in methods:
        match = suggest(fn, methods)
        hint = (
            f"did you mean `{match}`?" if match else f"set fn to one of {[*methods]}."
        )
        raise ValueError(f"{name} has no method `{fn}`, {hint}")
    return methods[fn]


def make_node(item: Mapping[str, Any], model: Model) -> Node:
    """A node calls a method of an entry in model, forward by default, or the function fn."""
    item = drop_null(item)
    name = item.get("module") or item.get("fn")
    check_options(item, NODE_OPTIONS, f"pipeline node {name}")
    module, fn = item.pop("module", None), item.pop("fn", None)
    names = {k: item.pop(k) for k in ("inputs", "output") if k in item}
    if module is None:
        if fn is None:
            raise ValueError(f"pipeline node {item | names} needs `module` or `fn`.")
        fn = as_function(fn)
        name = getattr(fn, "__name__", type(fn).__name__)
        return Node(BoundCall(name, fn, **names), **item)
    if module not in model.members:
        raise ValueError(
            f"{module} in a pipeline is not one of {sorted(model.members)}."
        )
    fn = fn or "forward"
    reject(
        not isinstance(fn, str) or "." in fn,
        f"fn of {module} has to be the name of a method, not {fn}. To use a function of "
        "your own, make it a method of a model, see docs/config.md.",
    )
    name = module if fn == "forward" else f"{module}.{fn}"
    return Node(BoundCall(name, find_method(model, module, fn), **names), **item)


def make_named_call(
    name: str, item: Any, modules: dict[str, torch.nn.Module], prefix: str
) -> BoundCall:
    """item is a function, or has fn, inputs and output. If it is a module, it is added to
    modules, to move and save its weights.
    """
    if name == TOTAL:
        raise ValueError(f"{name} is the name of the total, rename that {prefix}.")
    item = drop_null(item) if isinstance(item, Mapping) else {"fn": item}
    check_options(item, CALL_OPTIONS, f"{prefix} {name}")
    if "fn" not in item:
        raise ValueError(f"{prefix} {name} needs `fn`, the path of a function.")
    fn = as_function(item.pop("fn"))
    if isinstance(fn, torch.nn.Module):
        modules[f"{prefix}_{name}"] = fn
    return BoundCall(f"{prefix} {name}", fn, default_output=name, **item)


def make_losses(
    config: Mapping[str, Any] | None,
    modules: dict[str, torch.nn.Module],
    prefix: str = "loss",
) -> list[Loss]:
    """Losses also take the options in LOSS_ONLY_OPTIONS."""
    losses = []
    for name, item in drop_null(config).items():
        options = {}
        if isinstance(item, Mapping):
            item = drop_null(item)
            check_options(item, LOSS_OPTIONS, f"{prefix} {name}")
            options = {k: item.pop(k) for k in LOSS_ONLY_OPTIONS if k in item}
        losses.append(Loss(make_named_call(name, item, modules, prefix), **options))
    return losses


def make_metrics(
    config: Mapping[str, Any] | None, modules: dict[str, torch.nn.Module]
) -> list[BoundCall]:
    metrics = []
    for name, item in drop_null(config).items():
        extra = LOSS_ONLY_OPTIONS & set(item if isinstance(item, Mapping) else ())
        reject(extra, f"{sorted(extra)} of metric {name} are only for losses.")
        metrics.append(make_named_call(name, item, modules, "metric"))
    return metrics


def expand_shortcuts(
    model: torch.nn.Module | Mapping[str, Any],
    single: Mapping[str, Any],
    shortcut: Mapping[str, Any],
    optimizers: Mapping[str, Any] | None,
    inference: Iterable[Mapping[str, Any]] | None,
) -> tuple[Model, dict[str, Any], Iterable[Mapping[str, Any]] | None]:
    """The full form of a config: entries of model by name, optimizers by name, and inference.

    single has the settings of an optimizer without a name. shortcut has those of the only
    node of a pipeline, which are set next to the model.
    """
    optimizers = drop_null(optimizers)
    if optimizers:
        extra = [k for k, v in {**single, **shortcut}.items() if v is not None]
        reject(extra, f"{extra} cannot be combined with `optimizers`, set them there.")

    is_single = isinstance(model, torch.nn.Module) or is_constructed(model)
    entries = {MODEL_NAME: model} if is_single else drop_null(model)
    reject(not entries, "`model` is empty.")

    if is_single and single["pipeline"] is None and not optimizers:
        node = {"module": MODEL_NAME} | drop_null(shortcut)
        sampler = node.pop("sampler", None)
        if sampler is not None:
            reject(inference, "set the sampler in `inference`, not next to the model.")
            inference = [node | {"sampler": sampler}]
        single = {**single, "pipeline": [node]}
    else:
        extra = [k for k, v in shortcut.items() if v is not None]
        reject(extra, f"{extra} belong to the nodes of `pipeline` when it is used.")
    return read_model(entries), optimizers or {OPTIMIZER_NAME: single}, inference


def check_optimizer(name: str, config: Mapping[str, Any]) -> None:
    check_options(config, OPTIMIZER_OPTIONS, f"optimizer {name}")
    interval = config.get("scheduler_interval")
    reject(
        interval not in (None, "step", "epoch"),
        f"scheduler_interval is `step` or `epoch`, not `{interval}`.",
    )
    repeat = config.get("repeat", 1)
    reject(
        not isinstance(repeat, int) or repeat < 1,
        f"repeat of optimizer {name} is a number of turns from 1, not `{repeat}`.",
    )
    limit = config.get("gradient_clip_val", 0)
    reject(
        not isinstance(limit, (int, float)) or limit < 0,
        f"gradient_clip_val of optimizer {name} is a number, or 0 for no limit, not "
        f"`{limit}`.",
    )
    where = "" if name == OPTIMIZER_NAME else f"optimizers.{name}."
    for key in ("pipeline", "loss"):
        reject(not config.get(key), f"`{where}{key}` is missing or empty.")


def check_phases(losses: Mapping[str, LossSet], validated: str) -> None:
    """Training needs a loss for every optimizer, and validation for the one it uses."""
    reject(
        all(loss.train_only for loss in losses[validated].losses),
        "every loss has `train_only: true`, but validation needs at least one.",
    )
    for name, loss_set in losses.items():
        val_only = [x.call.default_output for x in loss_set.losses if x.val_only]
        reject(
            len(val_only) == len(loss_set.losses),
            f"every loss of {name} has `val_only: true`, but training needs at least one.",
        )
        reject(
            val_only and name != validated,
            f"`val_only` losses {val_only} of {name} would never run, since only "
            f"{validated} is used in validation.",
        )


def make_plan(
    model: Model,
    optimizers: Mapping[str, Mapping[str, Any]],
    inference: Iterable[Mapping[str, Any]] | None = None,
    metrics: Mapping[str, Any] | None = None,
) -> Plan:
    """Build everything from the full form of a config, see expand_shortcuts."""
    modules = dict(model.modules)  # modules of losses are added
    plan = Plan(model=model, modules=modules, pipelines={}, losses={}, order=[])
    for name, config in optimizers.items():
        config = drop_null(config)
        check_optimizer(name, config)
        plan.order += [name] * config.pop("repeat", 1)
        plan.pipelines[name] = Pipeline(
            [make_node(item, model) for item in config.pop("pipeline")]
        )
        prefix = "loss" if len(optimizers) == 1 else f"loss_{name}"
        plan.losses[name] = LossSet(make_losses(config.pop("loss"), modules, prefix))
        plan.optimizers[name] = OptimizerConfig(**config)
    first = plan.order[0]
    check_phases(plan.losses, first)
    plan.metrics = MetricSet(make_metrics(metrics, modules))
    names = {logged_name(x.call) for x in plan.losses[first].losses}
    clash = names & {logged_name(x) for x in plan.metrics.metrics}
    reject(
        clash, f"{sorted(map(str, clash))} are both a loss and a metric, rename one."
    )

    if inference is not None:
        plan.inference = Pipeline([make_node(item, model) for item in inference])
    elif len(plan.pipelines) == 1:
        plan.inference = Pipeline(plan.pipelines[first].nodes)
    for node in plan.inference.exported_nodes() if plan.inference else []:
        try:
            describe_sampler(node.sampler)
        except ValueError as error:
            logger.warning(f"{node.name} can be trained but not exported: {error}")
    plan.param_groups = group_parameters(plan)
    return plan


def logged_name(call: BoundCall) -> str | None:
    return call.output or call.default_output


def get_members(plan: Plan) -> dict[str, list[str]]:
    """Names of modules for each entry of model, and for modules of losses."""
    losses = {k: [k] for k in plan.modules if k not in plan.model.modules}
    return plan.model.members | losses


def group_parameters(plan: Plan) -> dict[str, list[torch.nn.Parameter]]:
    """By name of optimizer. A single one trains everything, unless it has params."""
    first, modules = plan.order[0], plan.modules
    members = get_members(plan)
    if len(plan.optimizers) == 1 and plan.optimizers[first].params is None:
        return {first: list(torch.nn.ModuleList(modules.values()).parameters())}
    groups, used = {}, set()
    for name, config in plan.optimizers.items():
        reject(not config.params, f"`optimizers.{name}.params` needs names of modules.")
        names = list(config.params or [])
        unknown = set(names) - set(members)
        reject(
            unknown,
            f"{sorted(unknown)} in params of {name} are not in {sorted(members)}.",
        )
        names = [member for k in names for member in members[k]]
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
