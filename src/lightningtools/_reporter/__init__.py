"""Report values from anywhere in model code. Only depends on torch.

`from lightningtools import reporter` is the same object everywhere. It forwards to the
active run, which knows the current step and where to write. Without an active run, such as
in deployment, reporting does nothing.
"""

import sys
import warnings
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from typing import Any

import torch

TRAIN = "train"  # every other stage, such as val, is averaged and prefixes its names


class Writer:
    """Where a run writes to. Subclass this to support another logger."""

    # True if scalars are written on every step and in validation as they are, because the
    # logger decides when to log and averages by itself
    handles_scalars = False

    def write_scalars(self, values: Mapping[str, Any], step: int, **options: Any):
        raise NotImplementedError

    def write_media(self, name: str, value: Any, step: int):
        raise NotImplementedError


def usable_step(run: Any, step: int) -> int | None:
    """wandb counts steps by itself, and drops values for a step it is already past. That
    happens when logging often, or after resuming. None means its current step.
    """
    current = getattr(run, "step", None)
    return None if isinstance(current, int) and current > step else step


class WandbWriter(Writer):
    """Writes to the given wandb run, or the one started last."""

    def __init__(self, run=None):
        self.run = run

    def log(self, values, step):
        import wandb

        run = self.run or wandb.run
        if run is None:
            raise RuntimeError("call wandb.init() before reporting.")
        run.log(values, step=usable_step(run, step))

    def write_scalars(self, values, step, **options):
        self.log(values, step)

    def write_media(self, name, value, step):
        self.log({name: value}, step)


class Run:
    """State of the reporter during one training, validation or test run."""

    def __init__(
        self,
        writer: Writer,
        write_fns: Mapping[str, Callable[..., Any]],
        log_every: int = 50,
        turns: int = 1,
    ):
        self.writer = writer
        self.write_fns = write_fns
        self.log_every = log_every
        # number of consecutive steps to log, more than 1 if optimizers take turns
        self.turns = turns
        self.step = 0
        self.stage: str | None = None
        self.first_batch = True
        self.delayed: dict[str, dict[str, Any]] = {}
        self.totals: dict[str, tuple[Any, int]] = {}

    def set_step(self, step: int, stage: str = TRAIN) -> None:
        """Call before each batch. In other stages than train, step is the training step
        reached so far, scalars are averaged, and media is only logged for the first batch.
        """
        self.flush_delayed()
        self.first_batch = stage != self.stage
        if self.first_batch:
            self.flush_averages()
        self.step = step
        self.stage = stage

    @property
    def prefix(self):
        return "" if self.stage == TRAIN else f"{self.stage}_"

    def is_log_step(self):
        if self.stage != TRAIN:
            return self.first_batch
        return self.step % self.log_every < self.turns

    def scalars(self, values, **options):
        if self.stage is None:
            return
        if self.writer.handles_scalars:
            self.writer.write_scalars(values, self.step, **options)
        elif self.stage != TRAIN:
            for name, value in values.items():
                total, count = self.totals.get(self.prefix + name, (0, 0))
                self.totals[self.prefix + name] = (total + to_number(value), count + 1)
        elif self.is_log_step():
            values = {name: to_number(value) for name, value in values.items()}
            self.writer.write_scalars(values, self.step, **options)

    def media(self, name, tag, args, kwargs):
        if self.stage is not None and self.is_log_step():
            self.write_media(name, tag, args, kwargs)

    def write_media(self, name, tag, args, kwargs):
        value = self.write_fns[tag](*to_cpu(args), **to_cpu(kwargs))
        self.writer.write_media(self.prefix + name, value, self.step)

    def delay(self, name, tag, reducer, kwargs):
        if self.stage is None or not self.is_log_step():
            return
        stored = self.delayed.setdefault(name, {"tag": tag, "kwargs": {}})
        if stored["tag"] != tag:
            raise ValueError(
                f"{name} was reported with tag {stored['tag']} before, not {tag}."
            )
        for k, v in kwargs.items():
            if reducer is not None and k in reducer and k in stored["kwargs"]:
                v = reducer[k](stored["kwargs"][k], v)
            stored["kwargs"][k] = v

    @torch.no_grad()
    def flush_delayed(self):
        # was already filtered when stored
        delayed, self.delayed = self.delayed, {}
        for name, stored in delayed.items():
            if stored["tag"] in self.write_fns:
                self.write_media(name, stored["tag"], (), stored["kwargs"])
            else:
                self.scalars({name: take_scalar(name, stored["tag"], stored["kwargs"])})

    def flush_averages(self):
        if self.totals:
            averages = {k: total / count for k, (total, count) in self.totals.items()}
            self.totals = {}
            self.writer.write_scalars(averages, self.step)

    def close(self):
        self.flush_delayed()
        self.flush_averages()


class Reporter:
    """Media is anything reported with a tag that has a function registered, which turns
    the reported arguments into something the logger accepts. All others are scalars.
    """

    def __init__(self):
        self.write_fns: dict[str, Callable[..., Any]] = {}
        self.active: Run | None = None
        self.paused = False
        self.warned = False

    def register(self, tag: str, fn: Callable[..., Any]) -> None:
        self.write_fns[tag] = fn

    def register_dict(self, fns: Mapping[str, Callable[..., Any]]) -> None:
        self.write_fns.update(fns)

    @contextmanager
    def run(self, writer: Writer, log_every: int = 50, turns: int = 1):
        """Activate the reporter for a training loop. Lightning uses ReporterCallback."""
        previous = self.active
        run = Run(writer, self.write_fns, log_every, turns)
        self.active = run
        try:
            yield run
            run.close()
        finally:
            self.active = previous

    @contextmanager
    def pause(self):
        previous, self.paused = self.paused, True
        try:
            yield
        finally:
            self.paused = previous

    def current_run(self) -> Run | None:
        if self.paused:
            return None
        if self.active is None:
            self.warn_if_training()
        return self.active

    def warn_if_training(self):
        # deployment has no run either, but no gradients
        lightning = sys.modules.get("lightning.pytorch")
        if self.warned or lightning is None or not torch.is_grad_enabled():
            return
        self.warned = True
        warnings.warn(
            "nothing is reported, since no run is active. When training with lightning, "
            "add lightningtools.ReporterCallback() to the callbacks of the trainer.",
            stacklevel=4,
        )

    @torch.no_grad()
    def write(self, run, name, tag, args, kwargs):
        if tag in self.write_fns:
            run.media(name, tag, args, kwargs)
        elif args:
            run.scalars({name: args[0]}, **kwargs)
        else:
            run.scalars({name: take_scalar(name, tag, kwargs)}, **kwargs)

    def report(self, name, *args, tag=None, **kwargs):
        if (run := self.current_run()) is not None:
            self.write(run, name, tag, args, dict(kwargs))

    def report_dict(self, kwargs_dict, *, tag=None):
        """A dict from names to scalars, or to keyword arguments for media."""
        if (run := self.current_run()) is None:
            return
        if tag not in self.write_fns:
            run.scalars(kwargs_dict)
            return
        for name, kwargs in kwargs_dict.items():
            self.write(run, name, tag, (), kwargs)

    @torch.no_grad()
    def delayed_report(self, name, tag=None, reducer=None, **kwargs):
        """Collect arguments under the same name until the end of the batch. reducer maps
        arguments to functions that combine the old and new value, others are replaced.
        """
        if (run := self.current_run()) is not None:
            run.delay(name, tag, reducer, kwargs)

    def __getattr__(self, name):
        if name.startswith("on_") or name in ("setup", "teardown", "state_key"):
            raise AttributeError(
                "reporter is not a lightning callback anymore, use "
                "lightningtools.ReporterCallback() in the callbacks of the trainer."
            )
        raise AttributeError(f"reporter has no attribute {name}")


def take_scalar(name, tag, kwargs):
    if "value" not in kwargs:
        raise ValueError(
            f"{name} has no value. For media, register a function for tag {tag!r} first."
        )
    return kwargs.pop("value")


def to_number(value):
    return value.detach().float().mean().item() if torch.is_tensor(value) else value


def to_cpu(data):
    if isinstance(data, torch.Tensor):
        return data.detach().cpu()
    if type(data) in (list, tuple):
        return type(data)(map(to_cpu, data))
    if type(data) is dict:
        return {k: to_cpu(v) for k, v in data.items()}
    return data
