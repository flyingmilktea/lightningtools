"""Pipelines and losses, wired by the names of values."""

import inspect
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import nullcontext
from typing import Any

import torch
from loguru import logger

from lightningtools.binding import BoundCall, MissingInputError
from lightningtools.runtime import call_sampler

# passed to every function in addition to the values of the batch
RESERVED_NAMES = {"step", "optimizer_idx"}

TOTAL = "loss"  # name of the sum of all losses
# used like the name of an optimizer, for the losses of validation and the inference pipeline
VALIDATION = "val"
INFERENCE = "inference"


def check_batch(batch: Mapping[str, Any]) -> None:
    if not hasattr(batch, "keys"):
        raise TypeError(
            f"a batch has to be a dict with a name for each value, not a "
            f"{type(batch).__name__}. Name the values with `names` in `data`, such as "
            "names: [image, label], or return a dict from the dataset."
        )
    if reserved := RESERVED_NAMES & set(batch):
        raise ValueError(f"{sorted(reserved)} in the batch are reserved, rename them.")


class OverwriteWarnings:
    """Warns once for each value that gets replaced, probably by accident."""

    def __init__(self):
        self.seen: set[tuple[str, str]] = set()

    def check(
        self, name: str, result: Iterable[str], values: Iterable[str], hint: str
    ) -> None:
        for key in result:
            if key in values and (name, key) not in self.seen:
                self.seen.add((name, key))
                logger.warning(f"{name} replaces `{key}`, which {hint}")


class Node:
    """One entry of a pipeline, which calls a module or function.

    Skipped until start_step, if cond is false, or if another optimizer than
    enabled_optim is active. With train_only, it is also skipped in validation,
    inference and export.
    overwrite silences the warning for replaced values.
    """

    def __init__(
        self,
        call: BoundCall,
        sampler: Callable[..., Any] | None = None,
        start_step: int | Iterable[int] = -1,
        cond: Any = True,
        enabled_optim: str | None = None,
        freeze: bool = False,
        overwrite: bool = False,
        train_only: bool = False,
    ):
        self.call = call
        self.name = call.name
        self.sampler = sampler
        self.start_step = (
            max(start_step) if isinstance(start_step, Iterable) else start_step
        )
        self.cond = cond
        self.enabled_optim = enabled_optim
        self.freeze = freeze
        self.overwrite = overwrite
        self.train_only = train_only

    def skip_reason(self, step: int, optimizer: str | None) -> str | None:
        if None not in (self.enabled_optim, optimizer) and (
            self.enabled_optim != optimizer
        ):
            return f"only runs for optimizer {self.enabled_optim}"
        if self.train_only and optimizer is None:
            return "only runs in training, so its output needs the name of its input"
        if step < self.start_step:
            return f"is skipped until step {self.start_step}"
        if not self.cond:
            return "is disabled by cond"
        return None

    def reads(self, name):
        if self.call.reads(name):
            return True
        if self.sampler is None:
            return False
        parameters = inspect.signature(self.sampler).parameters
        return name in parameters or any(
            p.kind is p.VAR_KEYWORD for p in parameters.values()
        )

    def __call__(self, values):
        with torch.no_grad() if self.freeze else nullcontext():
            if self.sampler is None:
                return self.call(**values)
            return call_sampler(self.sampler, self.call, values)


def explain_missing(
    error: MissingInputError, skipped: Iterable[tuple[Node, str]] | None
) -> MissingInputError:
    """Mention the skipped nodes that may be the reason."""
    notes = []
    for node, reason in skipped or ():
        if node.call.output in error.missing:
            notes.append(f" Note that {node.name} {reason}.")
        elif node.call.output is None and not error.is_misspelled:
            # it returns a dict, so its names are not known without running it
            notes.append(
                f" If it comes from {node.name}, note that {node.name} {reason}."
            )
    return MissingInputError(f"{error}{''.join(notes)}", error.missing)


class Pipeline:
    """Runs nodes in order. Each one sees the batch and all previous outputs."""

    def __init__(self, nodes: Iterable[Node], optimizer_names: Sequence[str] = ()):
        self.nodes = list(nodes)
        self.optimizer_names = optimizer_names
        self.warnings = OverwriteWarnings()
        self.skipped: list[tuple[Node, str]] = []

    def __call__(
        self, /, step: int = 0, optimizer_idx: int | None = None, **batch: Any
    ) -> dict[str, Any]:
        optimizer = (
            None if optimizer_idx is None else self.optimizer_names[int(optimizer_idx)]
        )
        context = {"step": step, "optimizer_idx": optimizer_idx}
        outputs: dict[str, Any] = {}
        self.skipped = []
        for node in self.nodes:
            if reason := node.skip_reason(step, optimizer):
                self.skipped.append((node, reason))
                continue
            values = batch | outputs | context
            try:
                result = node(values)
            except MissingInputError as error:
                raise explain_missing(error, self.skipped) from None
            if not node.overwrite:
                self.warnings.check(
                    node.name,
                    [key for key in result if not node.reads(key)],
                    values,
                    "it does not take as input. Set `overwrite: true` if intended.",
                )
            outputs |= result
        return outputs


class Loss:
    def __init__(self, call: BoundCall, scale: float = 1, start_step: int = -1):
        self.call = call
        self.scale = scale
        self.start_step = start_step

    def __call__(self, values: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v * self.scale for k, v in self.call(**values).items()}


class MetricSet:
    """Computes named metrics, which are logged next to the losses."""

    def __init__(self, metrics: Iterable[BoundCall]):
        self.metrics = list(metrics)
        self.warnings = OverwriteWarnings()

    def __call__(
        self,
        /,
        step: int = 0,
        skipped: Iterable[tuple[Node, str]] | None = None,
        **values: Any,
    ) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for metric in self.metrics:
            try:
                result = metric(**values, step=step)
            except MissingInputError as error:
                raise explain_missing(error, skipped) from None
            hint = "another metric has returned."
            self.warnings.check(metric.name, result, results, hint)
            results |= result
        return results


class LossSet:
    """Computes named losses."""

    def __init__(self, losses: Iterable[Loss]):
        self.losses = list(losses)
        self.warnings = OverwriteWarnings()

    def __call__(
        self,
        /,
        step: int = 0,
        skipped: Iterable[tuple[Node, str]] | None = None,
        **values: Any,
    ) -> dict[str, Any]:
        results: dict[str, Any] = {}
        for loss in self.losses:
            if step < loss.start_step:
                continue
            try:
                result = loss(values | {"step": step})
            except MissingInputError as error:
                raise explain_missing(error, skipped) from None
            name = loss.call.name
            self.warnings.check(name, result, results, "another loss has returned.")
            results |= result
        return results
