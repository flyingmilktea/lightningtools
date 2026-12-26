"""Makes a file in configs/stage replace an object, instead of mixing its arguments."""

from collections.abc import Iterable, Mapping
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
from loguru import logger
from omegaconf import DictConfig, OmegaConf, open_dict

# how to create the object, not its arguments
OPTIONS = {"_target_", "_partial_", "_convert_", "_recursive_"}


def drop_replaced_arguments(cfg: DictConfig) -> None:
    """Hydra merges a stage into the config key by key. When the stage changes a _target_,
    arguments of the old one would stay, and be used if the new one has the same names.
    """
    run = HydraConfig.get()
    stage = run.runtime.choices.get("stage")
    if stage is None or not isinstance(stage, str) or stage == "null":
        return
    overrides = list(run.overrides.task)
    without_stage = [x for x in overrides if x.lstrip("+").split("=")[0] != "stage"]
    if not any(x.startswith("+stage=") for x in overrides):
        without_stage.append("~stage")
    base = hydra.compose(run.job.config_name, without_stage)
    drop_arguments(
        cfg,
        to_dict(base),
        to_dict(hydra.compose(f"stage/{stage}")),
        {x.lstrip("+~").split("=")[0] for x in overrides},
    )


def to_dict(config: DictConfig) -> Any:
    return OmegaConf.to_container(config, resolve=False)


def drop_arguments(
    config: DictConfig,
    base: Mapping[str, Any],
    stage: Mapping[str, Any],
    overrides: Iterable[str],
    path: str = "",
) -> None:
    """overrides has the paths set on the command line, which are kept."""
    old, new = base.get("_target_"), stage.get("_target_")
    if None not in (old, new) and old != new:
        dropped = [
            key
            for key in base
            if key in config
            and key not in OPTIONS | set(stage)
            and not any(f"{x}.".startswith(f"{path}{key}.") for x in overrides)
        ]
        with open_dict(config):
            for key in dropped:
                config.pop(key)
        if dropped:
            logger.info(f"{path[:-1]} is now {new}, without {dropped} of {old}")
    for key, value in stage.items():
        if (
            isinstance(value, Mapping)
            and isinstance(base.get(key), Mapping)
            and OmegaConf.is_dict(config.get(key))
        ):
            drop_arguments(config[key], base[key], value, overrides, f"{path}{key}.")
