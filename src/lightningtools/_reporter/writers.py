"""Where reported values are written to. Must not import a logger when imported."""

from collections.abc import Mapping
from typing import Any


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
