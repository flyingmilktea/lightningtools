from collections.abc import Generator, Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

import torch
from torch.optim.lr_scheduler import _LRScheduler


class NoamLR(_LRScheduler):
    """
    Implements the Noam Learning rate schedule. This corresponds to increasing the learning rate
    linearly for the first ``warmup_steps`` training steps, and decreasing it thereafter proportionally
    to the inverse square root of the step number, scaled by the inverse square root of the
    dimensionality of the model. Time will tell if this is just madness or it's actually important.
    Parameters
    ----------
    warmup_steps: ``int``, required.
        The number of steps to linearly increase the learning rate.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int):
        self.warmup_steps = warmup_steps
        super().__init__(optimizer)

    def get_lr(self) -> list[float | torch.Tensor]:
        last_epoch = max(1, self.last_epoch)
        scale = self.warmup_steps**0.5 * min(
            last_epoch ** (-0.5), last_epoch * self.warmup_steps ** (-1.5)
        )
        return [base_lr * scale for base_lr in self.base_lrs]

    def state_dict(self):
        # Override so that we can change the lr on resume
        return {
            key: value
            for key, value in self.__dict__.items()
            if key not in ["base_lrs", "optimizer"]
        }

    def load_state_dict(self, state_dict):
        # Override so that we can change the lr on resume
        self.__dict__.update(
            {k: v for k, v in state_dict.items() if k not in ["base_lrs", "optimizer"]}
        )


class IgnoredOptimizer:
    """Stands in for an optimizer in an old checkpoint, without its state."""

    def __setstate__(self, state):
        pass


def make_dict(*args) -> dict:
    return {}


def names_of_optimizers(base: type = torch.optim.Optimizer) -> Iterator[str]:
    for cls in base.__subclasses__():
        yield f"{cls.__module__}.{cls.__qualname__}"
        yield from names_of_optimizers(cls)


@contextmanager
def ignore_pickled_optimizers(path: Any) -> Generator[None, None, None]:
    """Load checkpoints from when NoamLR still saved its whole optimizer. Torch refuses
    them by default, as loading any object can run code. This loads nothing in its place,
    which is safe, and NoamLR never used it. Other objects are still refused.
    """
    context: Any = nullcontext()
    find_refused = getattr(
        torch.serialization, "get_unsafe_globals_in_checkpoint", None
    )
    if path is not None and find_refused is not None:  # older torch refuses nothing
        try:
            refused = set(find_refused(path))
        except (OSError, RuntimeError, ValueError):  # for example a folder of deepspeed
            refused = set()
        if optimizers := refused & set(names_of_optimizers()):
            replaced: list[Any] = [(IgnoredOptimizer, name) for name in optimizers]
            # its state is in one, which torch cannot fill
            replaced += [(make_dict, "collections.defaultdict"), dict]
            context = torch.serialization.safe_globals(replaced)
    with context:
        yield
