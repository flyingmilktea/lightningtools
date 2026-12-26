"""Builds the training module from a config, and loads checkpoints into it."""

import inspect
from collections.abc import Generator, Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

import torch
from hydra.utils import get_class, instantiate
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from lightningtools.trainer import BaseLightningModule

TARGET = "lightningtools.trainer.BaseLightningModule"
# arguments of BaseLightningModule that can be set at the top level of the config
MODULE_KEYS = set(inspect.signature(BaseLightningModule).parameters) - {
    "lossfuncs",
    "optimizer_order",
    "train_stage",
}


def split_module_config(cfg: DictConfig) -> tuple[Any, dict[str, Any]]:
    """The class to train and its arguments. They are either all in lightning_module, or
    at the top level, where lightning_module can add a subclass and its other arguments.
    """
    config = dict(cfg.get("lightning_module") or {})
    module_cls = get_class(config.pop("_target_", TARGET))
    convert: dict[str, Any] = {}
    if "model" not in config:
        config |= {k: cfg[k] for k in cfg if k in MODULE_KEYS}
        # plain lists and dicts, which is what most functions and modules expect
        convert = {"_convert_": "all"}
    return module_cls, {
        k: instantiate(v, **convert) if OmegaConf.is_config(v) else v
        for k, v in config.items()
    }


def build_module(cfg: DictConfig) -> BaseLightningModule:
    module_cls, params = split_module_config(cfg)
    return module_cls(**params)


def load_pretrained_module(
    cfg: DictConfig, strict: bool = False
) -> BaseLightningModule:
    """Build the module from config with weights, but no optimizer state, from last_ckpt.

    Without strict, weights that are missing on either side are only logged. Fails if none
    match, since that means training would start from scratch.
    """
    module_cls, params = split_module_config(cfg)
    with ignore_pickled_optimizers(cfg.last_ckpt):
        module = module_cls.load_from_checkpoint(cfg.last_ckpt, **params, strict=strict)
    if not strict:
        report_loaded_weights(cfg.last_ckpt, module)
    return module


def report_loaded_weights(path, module):
    saved, expected = module.loaded_names, set(module.state_dict())
    matching = saved & expected
    if expected and not matching:
        raise ValueError(
            f"none of the {len(expected)} weights of the model are in {path}, "
            f"which has {sorted(saved)[:5]}..."
        )
    logger.info(f"loaded {len(matching)} of {len(expected)} weights from {path}")
    if expected - saved:
        logger.warning(f"not in the checkpoint: {sorted(expected - saved)}")
    if saved - expected:
        logger.warning(f"in the checkpoint but not used: {sorted(saved - expected)}")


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
