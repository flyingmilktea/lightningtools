"""Entry points. Everything with side effects on the process is in here."""

import lightningtools._train_extra  # noqa: F401

# isort: split
import difflib
import functools
import inspect
import logging
import os
import re
import secrets
import sys
import warnings
from pathlib import Path
from typing import Any

import hydra
import lightning as L
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_object, instantiate
from lightning.pytorch.callbacks import Checkpoint, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.utilities import rank_zero_only
from lightning.pytorch.utilities.exceptions import MisconfigurationException
from loguru import logger
from omegaconf import DictConfig, OmegaConf, open_dict

from lightningtools import ReporterCallback
from lightningtools._notes import add_note
from lightningtools.data import DataModule
from lightningtools.loading import (
    MANUAL_KEYS,
    MODULE_KEYS,
    build_module,
    ignore_pickled_optimizers,
    load_pretrained_module,
    own_module_config,
)
from lightningtools.resuming import AUTO
from lightningtools.stages import STAGE, drop_replaced_arguments

# also save on errors and ctrl-c, which older versions of lightning cannot
CHECKPOINT_OPTIONS: dict[str, Any] = (
    {"save_on_exception": True}
    if "save_on_exception" in inspect.signature(ModelCheckpoint).parameters
    else {}
)
# hydra runs this before it writes to the output folder
ASK_TO_RESUME = (
    "+hydra.callbacks.ask_to_resume={_target_: lightningtools.resuming.AskToResume}"
)
TOP_LEVEL_KEYS = MODULE_KEYS | {
    "data",
    "trainer",
    "lightning_module",
    "last_ckpt",
    "resume",
    "seed",
    "ray",
    "export",
}


def register_resolvers():
    if not OmegaConf.has_resolver("get_method"):
        OmegaConf.register_new_resolver("get_method", hydra.utils.get_method)
    if not OmegaConf.has_resolver("run_name"):
        OmegaConf.register_new_resolver("run_name", run_name)


def run_name():
    """${run_name:} in the config is the name of the output folder."""
    return Path(HydraConfig.get().runtime.output_dir).name


def adapt_override(argument):
    """Let options with a default be set without `+`, even if the config lacks them, and
    allow = in paths of checkpoints. Hydra rejects both.
    """
    if match := re.fullmatch(r"\+?stage=(.*)", argument):
        return f"+{STAGE}={match[1]}"
    if not re.match(
        r"(last_ckpt|resume|seed|print_results|compile)=|(trainer|ray|export)\.",
        argument,
    ):
        return argument
    key, _, value = argument.partition("=")
    if key in ("last_ckpt", "export.checkpoints") and not re.search(r"[\\'\"]", value):
        value = value.replace("=", "\\=")
    return f"++{key}={value}"


def adapt_overrides(arguments):
    # hydra does not accept null for a group that is not in the defaults list
    without_null = [x for x in arguments if not re.fullmatch(r"\+?stage=(null)?", x)]
    return [adapt_override(x) for x in without_null]


def is_not_ad(record):
    """False for the tips of lightning about products of its company."""
    return "Tip: For seamless cloud" not in record.getMessage()


def quiet_libraries():
    """Hide info messages such as each web request, which hydra shows for all libraries."""
    logging.getLogger("lightning.pytorch.utilities.rank_zero").addFilter(is_not_ad)
    if logging.getLogger().level == logging.DEBUG:  # hydra.verbose=true
        return
    for name in ("httpx", "httpx2", "httpcore", "urllib3"):
        if logging.getLogger(name).level == logging.NOTSET:
            logging.getLogger(name).setLevel(logging.WARNING)
    # it prints its messages itself, they would appear twice
    logging.getLogger("huggingface_hub").propagate = False


def hydra_entry_point(run, overrides=()):
    """Run with the config in ./configs, able to import python files in this folder.
    overrides are added to those on the command line.
    """

    @functools.wraps(run)
    def quiet_run(cfg):
        quiet_libraries()
        drop_replaced_arguments(cfg)
        check_names(cfg)
        return run(cfg)

    @functools.wraps(run)
    def entry_point():
        register_resolvers()
        sys.argv[1:] = [*adapt_overrides(sys.argv[1:]), *overrides]
        # same as python -m, which installed scripts do not do
        if str(Path.cwd()) not in sys.path and "" not in sys.path:
            sys.path.insert(0, str(Path.cwd()))
        os.environ["HYDRA_MAIN_MODULE"] = "__main__"
        # below uv run, ray would start workers with uv too, which fails in a subfolder of the
        # project. ray reads this when it is imported, which the config can do
        os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
        hydra.main(
            config_path=str(Path.cwd() / "configs"),
            config_name="config",
            version_base="1.3",
        )(quiet_run)()

    return entry_point


def ignore_ray_warnings():
    warnings.filterwarnings("ignore", module=r"ray\.")


def init_ray(options=None):
    """Start ray with fewer messages. options are arguments of ray.init, such as
    log_to_driver to see prints of workers.
    """
    import ray.data

    ray.data.DataContext.get_current().enable_progress_bars = False
    ray_logger = logging.getLogger("ray")
    while ray_logger.hasHandlers():
        ray_logger.removeHandler(ray_logger.handlers[0])
    # hides the execution plan that is logged in every epoch
    logging.getLogger("ray.data").setLevel(logging.WARNING)
    if not ray.is_initialized():
        defaults: dict[str, Any] = {
            "runtime_env": {"worker_process_setup_hook": ignore_ray_warnings},
            "log_to_driver": False,
        }
        ray.init(**(defaults | dict(options or {})))


def check_names(cfg):
    """Projects can have settings of their own at the top level, so only names that look
    like a misspelled one are an error. They would be ignored otherwise.
    """
    if "load_optimizer" in cfg:
        raise ValueError("`load_optimizer` in the config is now called `resume`.")
    unused = [str(key) for key in TOP_LEVEL_KEYS if key not in cfg]
    for key in set(map(str, cfg)) - TOP_LEVEL_KEYS:
        if match := difflib.get_close_matches(key, unused, 1, cutoff=0.85):
            raise ValueError(
                f"`{key}` in the config is not used, did you mean `{match[0]}`? "
                "Give it another name if it is a setting of your own."
            )


def check_config(cfg):
    """List everything that is missing at once, before loading anything."""
    missing = []
    own_config = own_module_config(cfg)
    # a subclass with arguments of its own may create its model from those
    if cfg.get("model") is None and len(own_config) < 2:
        missing.append("`model`, a module or several by name")
    if cfg.get("data") is None:
        missing.append("`data`, with `train` and optionally `val`")
    if cfg.get("resume") == AUTO:  # otherwise replaced before this
        raise ValueError(f"resume={AUTO} does not work with --multirun.")
    if cfg.get("resume", False) and cfg.get("last_ckpt") is None:
        missing.append(
            "`last_ckpt`, the checkpoint to `resume` from, and the output folder has none"
        )
    if missing:
        raise ValueError(f"the config has no {', and no '.join(missing)}.")


def find_targets(config):
    if OmegaConf.is_dict(config):
        if config.get("_target_") is not None:
            yield config["_target_"]
        config = config.values()
    elif not OmegaConf.is_list(config):
        return
    for value in config:
        yield from find_targets(value)


def as_loaded(function):
    return get_object(function) if isinstance(function, str) else function


def build_data(cfg):
    """`data` has arguments of DataModule, or a class of its own as _target_."""
    config = cfg.data
    for target in find_targets(config):
        get_object(target)
    # imported by the functions that load the data, so it is probably used
    if "ray" in sys.modules or cfg.get("ray") is not None:
        init_ray(cfg.get("ray"))
    if "_target_" in config:
        return instantiate(config)
    options = instantiate(config, _convert_="all")
    for key in ("transform", "collate_fn"):
        if key in options:
            options[key] = as_loaded(options[key])
    return DataModule(**options)


def keep_metrics(folder):
    """CSVLogger deletes the metrics from before resuming in the same folder."""
    if (metrics := folder / "metrics.csv").exists():
        number = 1
        while (path := folder / f"metrics-v{number}.csv").exists():
            number += 1
        metrics.rename(path)


def continue_wandb_run(config, folder, resume):
    """Log to the same run of wandb after resuming in the same output folder, by keeping its
    id there. Only if there is a single WandbLogger, without settings that pick a run.
    """
    loggers = config.get("logger")
    found = [
        item
        for item in (loggers if OmegaConf.is_list(loggers) else [loggers])
        if OmegaConf.is_dict(item)
        and str(item.get("_target_")).endswith(".WandbLogger")
    ]
    if len(found) != 1:
        return
    with open_dict(found[0]):
        found[0].setdefault("save_dir", str(folder))
        if {"id", "version", "experiment"} & set(found[0]):
            return
        if getattr(
            rank_zero_only, "rank", 0
        ):  # only the first process logs, and keeps the id
            return
        path = folder / "wandb_id"
        if not (resume and path.exists()):
            path.write_text(secrets.token_hex(4))
        found[0].id = path.read_text().strip()


def build_trainer(cfg):
    """Without a _target_, results go to the output folder of hydra by default.

    Gradients are clipped and accumulated by the module instead, see split_module_config.
    """
    config = cfg.get("trainer") or OmegaConf.create()
    if config.get("gradient_clip_algorithm") not in (None, "norm"):
        raise ValueError("gradient_clip_algorithm of the trainer can only be `norm`.")
    if "_target_" in config:
        # Trainer mutates its callbacks list, which hydra>=1.4 passes read-only
        manual: Any = {k: v for k, v in MANUAL_KEYS.items() if k in config}
        return instantiate(config, _convert_="partial", **manual)
    path = HydraConfig.get().runtime.output_dir
    continue_wandb_run(config, Path(path), cfg.get("resume"))
    options = instantiate(config, _convert_="all")
    for key in MANUAL_KEYS:
        options.pop(key, None)
    callbacks = list(options.pop("callbacks", None) or [])
    if options.get("enable_checkpointing", True) and not any(
        isinstance(callback, Checkpoint) for callback in callbacks
    ):
        callbacks.append(ModelCheckpoint(path, "last", **CHECKPOINT_OPTIONS))
    if "logger" not in options:
        keep_metrics(Path(path))
        options["logger"] = CSVLogger(path, name=None, version="")
    return L.Trainer(**({"default_root_dir": path} | options), callbacks=callbacks)


def train(cfg: DictConfig):
    os.chdir(hydra.utils.get_original_cwd())
    check_config(cfg)
    L.seed_everything(cfg.get("seed", 42), workers=True)
    # datasets may run models while they are created, for example to compute features
    with torch.no_grad():
        dm = build_data(cfg)
        trainer = build_trainer(cfg)
    # modules that override configure_callbacks may not add it, others replace this one
    trainer.callbacks.append(ReporterCallback())

    last_ckpt = cfg.get("last_ckpt")
    if cfg.get("resume", False) or last_ckpt is None:
        lightning_module = build_module(cfg)
        lightning_module.set_config(cfg)
        with ignore_pickled_optimizers(last_ckpt):
            try:
                trainer.fit(lightning_module, dm, ckpt_path=last_ckpt)
            except MisconfigurationException as error:
                if "restored a checkpoint with current_epoch" in str(error):
                    add_note(
                        error,
                        "max_epochs is the total, including the epochs before resuming.",
                    )
                raise
    else:
        lightning_module = load_pretrained_module(cfg)
        lightning_module.set_config(cfg)
        trainer.fit(lightning_module, dm)
    if path := getattr(trainer.checkpoint_callback, "best_model_path", None):
        logger.info(f"checkpoint: {path}")


main = hydra_entry_point(train, [ASK_TO_RESUME])


if __name__ == "__main__":
    main()
