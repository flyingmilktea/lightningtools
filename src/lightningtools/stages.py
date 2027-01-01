"""Makes a file in configs/stage replace an object, instead of mixing its arguments."""

from collections.abc import Iterable, Mapping
from typing import Any

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.errors import ConfigCompositionException
from loguru import logger
from omegaconf import DictConfig, OmegaConf, open_dict

# how to create the object, not its arguments
OPTIONS = {"_target_", "_partial_", "_convert_", "_recursive_"}
# applies a stage to the whole config, also without `# @package _global_` in its file
STAGE = "stage@_global_"


def selected_stages() -> dict[str, str]:
    """The key is STAGE if set on the command line, or `stage` if in the defaults list."""
    choices = HydraConfig.get().runtime.choices
    selected = {key: choices.get(key) for key in (STAGE, "stage")}
    return {
        k: v
        for k, v in selected.items()
        if isinstance(v, str) and v not in ("", "null")
    }


def describe_stage() -> str | None:
    """Name of the stage, or None if the config does not come from hydra."""
    if not HydraConfig.initialized():
        return None
    return next(iter(selected_stages().values()), "none")


def drop_replaced_arguments(cfg: DictConfig) -> None:
    """Hydra merges a stage into the config key by key. When the stage changes a _target_,
    arguments of the old one would stay, and be used if the new one has the same names.
    """
    selected = selected_stages()
    if not selected:
        return
    if len(selected) > 1:
        raise ValueError(
            f"stage {selected['stage']} is set in `defaults` of the config, so "
            f"stage={selected[STAGE]} cannot be used too. Remove it from `defaults`."
        )
    ((key, stage),) = selected.items()
    if key == "stage" and OmegaConf.is_dict(cfg.get("stage")):
        raise ValueError(
            f"stage {stage} in `defaults` has no effect. Remove it there and use "
            f"stage={stage} on the command line."
        )
    run = HydraConfig.get()
    overrides = list(run.overrides.task)
    without_stage = [x for x in overrides if x.lstrip("+").split("=")[0] != STAGE]
    if key == "stage":
        without_stage.append("~stage")
    base = hydra.compose(run.job.config_name, without_stage, return_hydra_config=True)
    groups = selected_groups(base.hydra.runtime.choices)
    changed = {
        group: choice
        for group, choice in selected_groups(run.runtime.choices).items()
        if group in groups and groups[group] != choice
    }
    without_stage += [f"{k}={v or 'null'}" for k, v in changed.items()]
    own_settings = compose_alone(stage, groups)
    if own_settings is None:
        return
    drop_arguments(
        cfg,
        to_dict(hydra.compose(run.job.config_name, without_stage)),
        to_dict(own_settings),
        {x.lstrip("+~").split("=")[0] for x in overrides},
    )


def selected_groups(choices: Mapping[str, Any]) -> dict[str, str | None]:
    """The config chosen for each group, such as {"model": "large"}."""
    return {
        group: choice
        for group, choice in choices.items()
        if not group.startswith("hydra/") and group not in (STAGE, "stage")
    }


def compose_alone(stage: str, groups: Iterable[str]) -> DictConfig | None:
    """Only what the stage sets itself, without the configs of groups it switches to."""
    # `override /model: large` in a stage needs the group to exist. Removing it again
    # leaves out what is in large.yaml
    placeholders = [x for group in groups for x in (f"+{group}=_", f"~{group}")]
    try:
        return hydra.compose(overrides=[*placeholders, f"+{STAGE}={stage}"])
    except ConfigCompositionException as error:
        # hydra has no such way for groups with a list of configs
        logger.warning(
            f"arguments of objects that stage {stage} replaces are kept, because it "
            f"could not be read separately: {error}"
        )
        return None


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
