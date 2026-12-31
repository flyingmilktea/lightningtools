"""Builds the training module from a config, and loads checkpoints into it."""

import functools
import inspect
import re
from collections.abc import Collection, Generator, Iterable, Iterator
from contextlib import contextmanager, nullcontext
from glob import glob, has_magic
from typing import Any

import torch
from hydra.utils import get_class, get_object, instantiate
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from lightningtools.trainer import BaseLightningModule

TARGET = "lightningtools.trainer.BaseLightningModule"
# arguments of BaseLightningModule that can be set at the top level of the config
MODULE_KEYS = set(inspect.signature(BaseLightningModule).parameters)
# arguments of the trainer that lightning does not allow with manual optimization, and the
# value that turns them off. The module has its own version of the first two
MANUAL_KEYS = {
    "gradient_clip_val": None,
    "accumulate_grad_batches": 1,
    "gradient_clip_algorithm": None,
}
# settings that are or contain an optimizer, scheduler or sampler, see add_partial
DELAYED_KEYS = {
    "optimizer",
    "scheduler",
    "sampler",
    "optimizers",
    "pipeline",
    "inference",
}


def get_function(
    path: str, args: Collection[Any] = (), kwargs: dict[str, Any] | None = None
) -> Any:
    """The function at path, with some arguments set."""
    function = get_object(path)
    if not args and not kwargs:
        return function

    # not a partial, since hydra replaces those with its own kind that cannot be saved
    @functools.wraps(function)
    def with_arguments(*more_args, **more_kwargs):
        return function(*args, *more_args, **((kwargs or {}) | more_kwargs))

    return with_arguments


def use_plain_functions(value: Any) -> Any:
    """Functions with _partial_ in the arguments of a scheduler, such as in LambdaLR, become
    part of checkpoints. Those made by hydra 1.4 cannot be saved.
    """
    if isinstance(value, list):
        return [use_plain_functions(item) for item in value]
    if not isinstance(value, dict):
        return value
    value = {k: use_plain_functions(v) for k, v in value.items()}
    if not value.get("_partial_") or {"_convert_", "_recursive_"} & set(value):
        return value
    kwargs = {k: v for k, v in value.items() if k not in ("_target_", "_partial_")}
    return {
        "_target_": f"{__name__}.{get_function.__name__}",
        "path": value["_target_"],
        "args": kwargs.pop("_args_", []),
        "kwargs": kwargs,
    }


def add_partial(key: str | None, value: Any) -> Any:
    """Add _partial_ to optimizers, schedulers and samplers, unless it is already set.

    They need the parameters, optimizer or network, which only exist later. Samplers that
    are a class are created, only their __call__ needs the network.
    """
    if key == "loss":
        return value
    if isinstance(value, list):
        return [add_partial(None, item) for item in value]
    if not isinstance(value, dict):
        return value
    if key in ("optimizer", "scheduler", "sampler") and "_target_" in value:
        if key == "sampler" and isinstance(get_object(value["_target_"]), type):
            return value
        if key == "scheduler":
            value = {k: use_plain_functions(v) for k, v in value.items()}
        return {"_partial_": True} | value
    return {k: add_partial(k, v) for k, v in value.items()}


def create(key: str, value: Any, **convert: Any) -> Any:
    if not OmegaConf.is_config(value):
        return value
    if key in DELAYED_KEYS:
        value = add_partial(key, OmegaConf.to_container(value, resolve=True))
    return instantiate(value, **convert)


def is_used(cfg: DictConfig, key: Any) -> bool:
    """Whether other parts of the config seem to refer to a key at the top level, such as
    ${loss}, ${..loss}, ${loss.ce} and ${resolver:loss}, but not ${other.loss}.
    """
    config: Any = OmegaConf.to_container(cfg)
    others = str({k: v for k, v in config.items() if k != key})
    return re.search(rf"\$\{{[^}}]*(?<![\w.])(\.\.+)?{key}\b", others) is not None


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
    # projects can have a `model` group of their own
    elif unused := sorted(
        k for k in cfg if k in MODULE_KEYS - {"model"} and not is_used(cfg, k)
    ):
        # not an error, since is_used cannot find everything
        logger.warning(
            f"{unused} at the top level of the config do not seem to be used, since `model` "
            "is in `lightning_module`. Move them there too."
        )
    for key in ("gradient_clip_val", "accumulate_grad_batches"):
        value = (cfg.get("trainer") or {}).get(key)
        if value is not None:
            if config.get(key) not in (None, value):
                raise ValueError(f"{key} is also set in the trainer, remove one.")
            config[key] = value
    return module_cls, {k: create(k, v, **convert) for k, v in config.items()}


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


def find_checkpoints(paths: str | Iterable[str]) -> list[str]:
    """Paths of checkpoints, given as a path, a pattern such as run/*.ckpt, or a list."""
    found = []
    for path in [paths] if isinstance(paths, str) else paths:
        matches = sorted(glob(path)) if has_magic(path) else [path]
        if not matches:
            raise ValueError(f"no checkpoint matches {path}.")
        found += matches
    if not found:
        raise ValueError("the list of checkpoints is empty.")
    return list(dict.fromkeys(found))


def read_weights(path: str, regular: bool = False) -> tuple[int, dict[str, Any]]:
    """The training step and weights of a checkpoint. If weights were averaged in training,
    regular picks those that were not.
    """
    with ignore_pickled_optimizers(path):
        # only reads what is used, so many large checkpoints do not fill the memory
        checkpoint = torch.load(path, map_location="cpu", mmap=True)
    if regular and "current_model_state" not in checkpoint:
        raise ValueError(f"{path} has no other weights, they were not averaged.")
    weights = checkpoint["current_model_state" if regular else "state_dict"]
    return checkpoint["global_step"], weights


def average_checkpoints(
    paths: Iterable[str], decay: float | None = None, regular: bool = False
) -> dict[str, Any]:
    """Average the weights of checkpoints, equally or with an exponential moving average in
    the order of their training steps. Values that are not floats are from the last one.
    """
    if decay is not None and not 0 <= decay < 1:
        raise ValueError(f"decay has to be at least 0 and below 1, not {decay}.")
    checkpoints = [(*read_weights(path, regular), path) for path in paths]
    checkpoints.sort(key=lambda checkpoint: checkpoint[0])
    average: dict[str, Any] = {}
    previous: tuple[int, dict[str, Any]] | None = None
    used = 0
    for step, weights, path in checkpoints:
        if previous is not None:
            if different := previous[1].keys() ^ weights.keys():
                raise ValueError(
                    f"{path} has other weights than the rest: {sorted(different)[:5]}"
                )
            if step == previous[0] and all(
                torch.equal(v, previous[1][k]) for k, v in weights.items()
            ):
                logger.info(f"skipped {path}, it is the same as the one before")
                continue
        used += 1
        previous = step, weights
        logger.info(f"averaging {path} of step {step}")
        for name, value in weights.items():
            if used == 1 or not value.is_floating_point():
                # half precision would add up rounding errors
                is_half = value.is_floating_point() and value.dtype.itemsize < 4
                average[name] = value.float() if is_half else value.clone()
            else:
                average[name].lerp_(
                    value.to(average[name].dtype),
                    1 / used if decay is None else 1 - decay,
                )
    assert previous is not None
    return {name: value.to(previous[1][name].dtype) for name, value in average.items()}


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
            # optimizers keep their state in a defaultdict, which torch cannot fill
            replaced += [(make_dict, "collections.defaultdict"), dict]
            context = torch.serialization.safe_globals(replaced)
    with context:
        yield
