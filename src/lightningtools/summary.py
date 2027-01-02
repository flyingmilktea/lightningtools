"""Describes what a module is going to run, to notice settings that do not do what was meant."""

import functools
from collections.abc import Callable
from typing import Any

import torch
from rich.console import Console
from rich.table import Table
from rich.text import Text
from torch.optim.lr_scheduler import ReduceLROnPlateau

from lightningtools.binding import BoundCall
from lightningtools.pipeline import Loss, Node, Pipeline, describe_sampler
from lightningtools.stages import describe_stage

Rows = list[tuple[str, list[str]]]


def name_of(fn: Any) -> str:
    while isinstance(fn, functools.partial):
        fn = fn.func
    return getattr(fn, "__name__", type(fn).__name__)


def describe_inputs(call: BoundCall) -> str:
    """Arguments and where they come from. Leaves out optional ones not set in `inputs`."""
    if call.takes_everything:
        return "(...)"
    names = [
        name if name == value else f"{name}={value}"
        for name, value in call.inputs.items()
        if name in call.required
    ]
    return f"({', '.join(names)})"


def describe_node(node: Node) -> str:
    text = node.name + describe_inputs(node.call)
    if node.call.output is not None:
        text += f" → {node.call.output}"
    notes = {
        "train only": node.train_only,
        "frozen": node.freeze,
        "disabled by cond": not node.cond,
        f"from step {node.start_step}": node.start_step > 0,
    }
    notes = [note for note, applies in notes.items() if applies]
    return f"{text}  ({', '.join(notes)})" if notes else text


def describe_call(call: BoundCall) -> str:
    """A loss or metric, with its name and that of the function."""
    name, function = call.default_output, name_of(call.fn)
    inputs = describe_inputs(call)
    return f"{name}{inputs}" if name == function else f"{name}: {function}{inputs}"


def describe_loss(loss: Loss) -> str:
    text = describe_call(loss.call)
    if loss.scale != 1:
        text += f" × {loss.scale:g}"
    notes = ["train only"] if loss.train_only else []
    notes += ["validation only"] if loss.val_only else []
    if loss.start_step > 0:
        notes.append(f"from step {loss.start_step}")
    return f"{text}  ({', '.join(notes)})" if notes else text


def describe_parts(owner: Any, parts: str, describe: Callable[[Any], str]) -> list[str]:
    """Subclasses can replace pipelines, losses and metrics with functions of their own."""
    if owner is None:
        return []
    if not hasattr(owner, parts):
        return [name_of(owner)]
    return [describe(part) for part in getattr(owner, parts)]


def describe_optimizer(optimizer: torch.optim.Optimizer) -> str:
    # schedulers have already changed lr
    rates = {x.get("initial_lr", x.get("lr")) for x in optimizer.param_groups}
    rates = ", ".join(f"{float(rate):g}" for rate in rates if rate is not None)
    return f"{type(optimizer).__name__}, lr {rates}"


def describe_scheduler(module: Any, config: Any) -> str:
    name = type(config.scheduler).__name__
    if isinstance(config.scheduler, ReduceLROnPlateau):
        monitor = module.scheduler_monitors.get(config.scheduler)
        return name if monitor is None else f"{name}, follows {monitor}"
    every = f"{config.frequency} {config.interval}s"
    return (
        f"{name}, updated every {config.interval if config.frequency == 1 else every}"
    )


def describe_optimizers(module: Any, trainer: Any) -> Rows:
    names = list(dict.fromkeys(module.optimizer_order))
    if len(names) != len(trainer.optimizers) or len(names) == 1:
        # subclasses can create any number of them
        names = [""] * len(trainer.optimizers)
    rows: Rows = []
    for name, optimizer in zip(names, trainer.optimizers):
        schedulers = [
            describe_scheduler(module, config)
            for config in trainer.lr_scheduler_configs
            if config.scheduler.optimizer is optimizer
        ]
        rows.append((f"optimizer {name}", [describe_optimizer(optimizer)]))
        rows.append((f"scheduler {name}", schedulers))
    return rows or [("optimizer", [])]


def describe_clipping(module: Any, names: list[str]) -> list[str]:
    limits = {name: module.clip_val_of(name) for name in names}
    texts = {k: f"gradient norm {v:g}" if v else "none" for k, v in limits.items()}
    if len(set(texts.values())) > 1:
        return [f"{name}: {text}" for name, text in texts.items()]
    return [text for text in set(texts.values()) if text != "none"]


def describe_run(module: Any, trainer: Any) -> Rows:
    """Rows with a title and lines, for a BaseLightningModule that is about to train."""
    order = module.optimizer_order
    names = list(dict.fromkeys(order))
    rows: Rows = []
    if (stage := describe_stage()) is not None:
        rows.append(("stage", [stage]))
    for name in names:
        suffix = "" if len(names) == 1 else f" {name}"
        nodes = describe_parts(module.pipelines[name], "nodes", describe_node)
        rows.append((f"train{suffix}", nodes))
        losses = describe_parts(module.losses[name], "losses", describe_loss)
        rows.append((f"loss{suffix}", losses))
    if len(names) > 1:
        turns = "all on every batch" if module.same_batch else "one batch each"
        rows.append(("turns", [f"{', '.join(order)}, {turns}"]))
    rows.append(("metrics", describe_parts(module.metrics, "metrics", describe_call)))
    rows += describe_optimizers(module, trainer)
    rows.append(("clipping", describe_clipping(module, names)))
    if (batches := module.accumulate_grad_batches) > 1:
        rows.append(("accumulation", [f"{batches} batches for each step"]))
    inference = module.inference_pipeline
    if inference is None:
        rows.append(("export", ["not possible until `inference` is set"]))
    elif not hasattr(inference, "nodes"):
        rows.append(("export", [name_of(inference)]))
    else:
        rows.append(("export", [describe_export(inference)]))
    return rows


def describe_export(inference: Pipeline) -> str:
    texts, failing = [], []
    for node in inference.exported_nodes():
        sampler = "" if node.sampler is None else f" with {name_of(node.sampler)}"
        texts.append(node.name + sampler)
        try:
            describe_sampler(node.sampler)
        except ValueError:
            failing.append(name_of(node.sampler))
    note = f"  (not possible with {', '.join(failing)})" if failing else ""
    return " → ".join(texts) + note


def make_table(rows: Rows) -> Table:
    """In the style of the model summary of lightning."""
    table = Table(show_header=False)
    table.add_column(style="bold magenta", no_wrap=True)
    table.add_column()
    for title, lines in rows:
        # Text, since names in [] would be read as a style
        text = Text("\n".join(lines)) if lines else Text("none", style="dim")
        text.highlight_regex(r"  \(.*\)$", "dim italic")  # notes about a node or loss
        table.add_row(title.strip(), text)
    return table


def print_run(module: Any, trainer: Any) -> None:
    console = Console()
    if not console.is_terminal:
        console = Console(width=160)  # would be 80 in a file
    console.print(make_table(describe_run(module, trainer)))
