"""Entry points. Everything with side effects on the process is in here."""

import functools
import logging
import os
import sys
import warnings
from pathlib import Path
from typing import Any

import hydra
import lightning as L
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from lightningtools import ReporterCallback
from lightningtools.trainer import load_pretrained_module


def register_resolvers():
    if not OmegaConf.has_resolver("get_method"):
        OmegaConf.register_new_resolver("get_method", hydra.utils.get_method)


def hydra_entry_point(run):
    """Run with the config in ./configs, able to import python files in this folder."""

    @functools.wraps(run)
    def entry_point():
        register_resolvers()
        # same as python -m, which installed scripts do not do
        if str(Path.cwd()) not in sys.path and "" not in sys.path:
            sys.path.insert(0, str(Path.cwd()))
        os.environ["HYDRA_MAIN_MODULE"] = "__main__"
        hydra.main(
            config_path=str(Path.cwd() / "configs"),
            config_name="config",
            version_base="1.3",
        )(run)()

    return entry_point


def ignore_ray_warnings():
    warnings.filterwarnings("ignore", module=r"ray\.")


def init_ray(options=None):
    """options are arguments of ray.init, such as log_to_driver to see prints of workers."""
    import ray.data

    ray.data.DataContext.get_current().enable_progress_bars = False
    ray_logger = logging.getLogger("ray")
    while ray_logger.hasHandlers():
        ray_logger.removeHandler(ray_logger.handlers[0])
    if not ray.is_initialized():
        defaults: dict[str, Any] = {
            "runtime_env": {"worker_process_setup_hook": ignore_ray_warnings},
            "log_to_driver": False,
        }
        ray.init(**(defaults | dict(options or {})))


@hydra_entry_point
def main(cfg: DictConfig):
    os.chdir(hydra.utils.get_original_cwd())
    init_ray(cfg.get("ray"))

    L.seed_everything(cfg.get("seed", 42), workers=True)
    with torch.no_grad():
        dm = instantiate(cfg.data_module.data_module)
        # Trainer mutates its callbacks list, which hydra>=1.4 passes read-only
        trainer = instantiate(cfg.trainer, _convert_="partial")
    # modules that override configure_callbacks may not add it, others replace this one
    trainer.callbacks.append(ReporterCallback())

    if cfg.load_optimizer or cfg.last_ckpt is None:
        lightning_module = instantiate(cfg.lightning_module)
        lightning_module.set_config(cfg)
        trainer.fit(lightning_module, dm, ckpt_path=cfg.last_ckpt)
    else:
        lightning_module = load_pretrained_module(cfg)
        lightning_module.set_config(cfg)
        trainer.fit(lightning_module, dm)
