"""Asks whether to continue a run, if its folder already has a checkpoint."""

import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch
from hydra.experimental.callback import Callback
from loguru import logger
from omegaconf import DictConfig, OmegaConf, open_dict, read_write

from lightningtools.loading import ignore_pickled_optimizers

# tells the processes that lightning starts for more GPUs what was chosen in the first one
CHOSEN = "LIGHTNINGTOOLS_RESUME_FROM"
# resume if there is a checkpoint, otherwise start
AUTO = "auto"


class AskToResume(Callback):
    """Runs before hydra writes to the output folder, which replaces the config of the run
    that is already there. The entry point of training adds it to the config of hydra.
    """

    def on_run_start(self, config: DictConfig, **kwargs: Any) -> None:
        try:
            choose_run(config)
        except Exception:  # noqa: BLE001, hydra would only warn, and train in that folder
            traceback.print_exc()
            sys.exit(1)


def choose_run(cfg: DictConfig) -> None:
    """Set last_ckpt and resume to continue the run in the output folder, or change the
    folder to start a new one. Does nothing if there is no checkpoint in it.
    """
    resume = cfg.get("resume")
    if resume not in (None, True, False, AUTO):
        raise ValueError(f"resume has to be true, false or {AUTO}, not `{resume}`.")
    is_auto = resume == AUTO
    if resume and not is_auto and cfg.get("last_ckpt") is not None:
        return
    if "LOCAL_RANK" in os.environ and CHOSEN in os.environ:
        checkpoint = os.environ[CHOSEN]
        resume = bool(checkpoint)
    else:
        folder = Path(str(OmegaConf.select(cfg, "hydra.run.dir")))
        checkpoint = find_last_checkpoint(folder)
        if checkpoint is not None:
            if resume is None:
                resume = ask(f"{folder} already has {describe(checkpoint)}. Resume it?")
            if not resume:
                check_is_single(folder)
                move_run(cfg, next_free(folder))
        os.environ[CHOSEN] = str(checkpoint) if resume and checkpoint else ""
    if resume and checkpoint:
        with open_dict(cfg):
            cfg.last_ckpt = str(checkpoint)
            cfg.resume = True
        logger.info(f"resuming from {checkpoint}")
    elif is_auto:
        cfg.resume = False


def is_one_of_several() -> bool:
    """Started by torchrun, where each process decides without knowing of the others."""
    return "LOCAL_RANK" in os.environ and os.environ.get("WORLD_SIZE") != "1"


def check_is_single(folder: Path) -> None:
    if is_one_of_several():
        sys.exit(
            f"{folder} already has a checkpoint, and processes of torchrun cannot agree on "
            "the name of a new folder. Set hydra.run.dir to one."
        )


def move_run(cfg: DictConfig, folder: Path) -> None:
    with read_write(cfg.hydra):
        cfg.hydra.run.dir = str(folder)
    logger.info(f"starting a new run in {folder}")


def find_last_checkpoint(folder: Path) -> Path | None:
    """The newest one. Also in subfolders, which a ModelCheckpoint in the config can use, but
    not those of other runs.
    """
    # last.ckpt can be a copy of another one, from the same moment
    return max(
        (path for path in folder.rglob("*.ckpt") if not is_of_other_run(path, folder)),
        key=lambda path: (path.stat().st_mtime, path.name.startswith("last")),
        default=None,
    )


def is_of_other_run(checkpoint: Path, folder: Path) -> bool:
    """Hydra adds .hydra to the folder of each run."""
    between = checkpoint.relative_to(folder).parents
    return any((folder / x / ".hydra").exists() for x in between if x != Path())


def next_free(folder: Path) -> Path:
    """The folder with -v1 behind its name, or the first number that is not used yet."""
    number = 1
    while (path := folder.with_name(f"{folder.name}-v{number}")).exists():
        number += 1
    return path


def describe(checkpoint: Path) -> str:
    saved = time.strftime("%Y-%m-%d %H:%M", time.localtime(checkpoint.stat().st_mtime))
    try:
        with ignore_pickled_optimizers(checkpoint):
            # reads no weights. torch 2.2 only takes a string with mmap
            state = torch.load(str(checkpoint), map_location="cpu", mmap=True)
        return f"a checkpoint of step {state['global_step']}, saved {saved}"
    except Exception as error:  # noqa: BLE001, resuming will raise it if it matters
        return f"{checkpoint.name}, saved {saved}, which cannot be read ({error})"


def ask(question: str) -> bool:
    if is_one_of_several() or not sys.stdin.isatty():
        sys.exit(
            f"{question} There is no terminal to answer in, so set resume=true to continue "
            "that run, or resume=false to start a new one next to it. For jobs that restart "
            f"by themselves, resume={AUTO} continues if there is a checkpoint."
        )
    while True:
        try:
            answer = input(f"{question} [y/n] ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            sys.exit("\nstopped, nothing was changed.")
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
