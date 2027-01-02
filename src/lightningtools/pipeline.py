"""Pipelines and losses, wired by the names of values."""

import inspect
from collections.abc import Callable, Iterable, Mapping
from contextlib import nullcontext
from functools import partial
from typing import Any

import torch
from loguru import logger
from omegaconf import OmegaConf

from lightningtools.binding import BoundCall, MissingInputError
from lightningtools.runtime import call_sampler, get_settings, reads_input

# step and optimizer_idx are passed to every function in addition to the values of the batch,
# and skipped to losses and metrics
RESERVED_NAMES = {"step", "optimizer_idx", "skipped"}

TOTAL = "loss"  # name of the sum of all losses


def check_batch(batch: Mapping[str, Any]) -> None:
    if not hasattr(batch, "keys"):
        raise TypeError(
            f"a batch has to be a dict with a name for each value, not a "
            f"{type(batch).__name__}. Name the values with `names` in `data`, such as "
            "names: [image, label], or return a dict from the dataset."
        )
    check_reserved(batch, "in the batch")


def check_reserved(names: Iterable[str], where: str) -> None:
    if reserved := RESERVED_NAMES & set(names):
        raise ValueError(f"{sorted(reserved)} {where} are reserved, rename them.")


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

    Skipped until start_step, or if cond is false. With train_only, it is also skipped in
    validation, inference and export.
    overwrite silences the warning for replaced values.
    """

    def __init__(
        self,
        call: BoundCall,
        sampler: Callable[..., Any] | None = None,
        start_step: int = -1,
        cond: Any = True,
        freeze: bool = False,
        overwrite: bool = False,
        train_only: bool = False,
    ):
        self.call = call
        self.name = call.name
        self.sampler = sampler
        self.start_step = start_step
        self.cond = cond
        self.freeze = freeze
        self.overwrite = overwrite
        self.train_only = train_only
        self.warned: set[str] = set()

    def skip_reason(self, step: int, is_training: bool) -> str | None:
        if self.train_only and not is_training:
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
        return reads_input(self.sampler, name)

    def __call__(self, values):
        with torch.no_grad() if self.freeze else nullcontext():
            if self.sampler is None:
                return self.call(**values)
            self.warn_unused(self.sampler, values)
            return call_sampler(self.sampler, self.call, values)

    def warn_unused(self, sampler: Callable[..., Any], values: Iterable[str]) -> None:
        """About arguments such as mask=None, unless the config decides on their value."""
        chosen = set(sampler.keywords) if isinstance(sampler, partial) else set()
        unused = get_settings(sampler) & set(values)
        for name in sorted(unused - chosen - RESERVED_NAMES - self.warned):
            self.warned.add(name)
            logger.warning(
                f"the sampler of {self.name} does not get `{name}` of the batch, since "
                "arguments with a default are settings. Remove the default to use it, or "
                "set it in the config if this is intended."
            )


def import_path(fn: Any, what: str) -> str:
    name = getattr(fn, "__qualname__", "<")
    if "<" in name or "." in name or fn.__module__ == "__main__":
        raise ValueError(f"{what} has to be a function in an importable module.")
    return f"{fn.__module__}.{name}"


def describe_sampler(sampler: Any) -> dict[str, Any] | None:
    """What an export stores of it. It is an error if it cannot be exported."""
    if sampler is None:
        return None
    fn, args, kwargs = sampler, (), {}
    if isinstance(sampler, partial):
        fn, args, kwargs = sampler.func, sampler.args, sampler.keywords
    kwargs = {
        k: OmegaConf.to_container(v) if OmegaConf.is_config(v) else v
        for k, v in kwargs.items()
    }
    if args:
        raise ValueError(f"set the arguments of sampler {sampler} by name.")
    if not inspect.isfunction(fn):
        raise ValueError(
            f"the sampler {type(fn).__name__} is an object, but only functions can be "
            "exported. Write it as a function, with its settings as arguments."
        )
    return {"target": import_path(fn, f"sampler {sampler}"), "kwargs": kwargs}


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

    def __init__(self, nodes: Iterable[Node]):
        self.nodes = list(nodes)
        self.warnings = OverwriteWarnings()
        self.skipped: list[tuple[Node, str]] = []

    def exported_nodes(self) -> list[Node]:
        # start_step no longer matters after training
        return [node for node in self.nodes if node.cond and not node.train_only]

    def __call__(
        self, /, step: int = 0, optimizer_idx: int | None = None, **batch: Any
    ) -> dict[str, Any]:
        """optimizer_idx is only set in training."""
        context = {"step": step, "optimizer_idx": optimizer_idx}
        outputs: dict[str, Any] = {}
        self.skipped = []
        for node in self.nodes:
            if reason := node.skip_reason(step, optimizer_idx is not None):
                self.skipped.append((node, reason))
                continue
            values = batch | outputs | context
            try:
                result = node(values)
            except MissingInputError as error:
                raise explain_missing(error, self.skipped) from None
            check_reserved(result, f"returned by {node.name}")
            if not node.overwrite:
                self.warnings.check(
                    node.name,
                    [key for key in result if not node.reads(key)],
                    values,
                    "it does not take as input. Set `overwrite: true` if intended.",
                )
            outputs |= result
        return outputs


def collect_results(
    calls: Iterable[Any],
    values: Mapping[str, Any],
    skipped: Iterable[tuple[Node, str]] | None,
    warnings: OverwriteWarnings,
    kind: str,
) -> dict[str, Any]:
    """Results by name of functions that do not use each other's results."""
    results: dict[str, Any] = {}
    for call in calls:
        try:
            result = call(**values)
        except MissingInputError as error:
            raise explain_missing(error, skipped) from None
        warnings.check(call.name, result, results, f"another {kind} has returned.")
        results |= result
    return results


class Loss:
    """One entry of a loss. With train_only, it is not part of the total in validation.
    With val_only, it is only part of that one.
    """

    def __init__(
        self,
        call: BoundCall,
        scale: float = 1,
        start_step: int = -1,
        train_only: bool = False,
        val_only: bool = False,
    ):
        if train_only and val_only:
            raise ValueError(f"{call.name} is set to both `train_only` and `val_only`.")
        self.call = call
        self.name = call.name
        self.scale = scale
        self.start_step = start_step
        self.train_only = train_only
        self.val_only = val_only

    def __call__(self, /, **values: Any) -> dict[str, Any]:
        return {k: v * self.scale for k, v in self.call(**values).items()}


class MetricSet:
    """Computes named metrics, which are logged next to the losses."""

    def __init__(self, metrics: Iterable[BoundCall]):
        self.metrics = list(metrics)
        self.warnings = OverwriteWarnings()

    def __call__(
        self,
        /,
        skipped: Iterable[tuple[Node, str]] | None = None,
        **values: Any,
    ) -> dict[str, Any]:
        return collect_results(
            self.metrics, values, skipped, self.warnings, kind="metric"
        )


class LossSet:
    """Computes named losses, except those before their start_step. optimizer_idx is only
    set in training, as for pipelines.
    """

    def __init__(self, losses: Iterable[Loss]):
        self.losses = list(losses)
        self.warnings = OverwriteWarnings()

    def active(self, step: int, is_training: bool) -> list[Loss]:
        return [
            loss
            for loss in self.losses
            if step >= loss.start_step
            and not (loss.val_only if is_training else loss.train_only)
        ]

    def __call__(
        self,
        /,
        step: int = 0,
        optimizer_idx: int | None = None,
        skipped: Iterable[tuple[Node, str]] | None = None,
        **values: Any,
    ) -> dict[str, Any]:
        active = self.active(step, optimizer_idx is not None)
        values["step"] = step
        return collect_results(active, values, skipped, self.warnings, kind="loss")
