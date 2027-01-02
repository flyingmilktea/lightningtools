from functools import reduce
from typing import Any

import torch


def detach_list(model_output):
    return [detach_any(v) for v in model_output]


def detach_values(model_output):
    return {k: detach_any(v) for k, v in model_output.items()}


def detach_any(item):
    if isinstance(item, torch.Tensor):
        return item.detach()
    if isinstance(item, dict):
        return detach_values(item)
    if isinstance(item, list):
        return detach_list(item)
    return item


def rsetattr(obj, attr, val):
    pre, _, post = attr.rpartition(".")
    return setattr(rgetattr(obj, pre) if pre else obj, post, val)


def rgetattr(obj, attr, *args):
    def _getattr(obj, attr):
        return getattr(obj, attr, *args)

    return reduce(_getattr, [obj] + attr.split("."))


def count_batches(trainer: Any) -> int:
    """Number of the current training batch, from 0 and over all epochs. It continues after
    resuming, and stays at the last one in validation.

    Lightning uses it for the steps in logs. Its global_step is different, which counts steps
    of all optimizers and is used for max_steps and checkpoints.
    """
    return max(trainer.fit_loop.epoch_loop.total_batch_idx, 0)
