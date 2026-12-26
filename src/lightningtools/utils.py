from functools import reduce

import torch

# former place, kept for existing configs
from lightningtools.lr_schedulers import NoamLR  # noqa: F401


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
