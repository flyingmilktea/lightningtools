"""Settings of WandbLogger that depend on the output folder. Nothing is sent to wandb."""

import pytest
from lightning.pytorch.utilities import rank_zero_only
from omegaconf import OmegaConf

from lightningtools.cli import continue_wandb_run

WANDB = {"_target_": "lightning.pytorch.loggers.WandbLogger", "project": "p"}
CSV = {"_target_": "lightning.pytorch.loggers.CSVLogger", "save_dir": "."}


def make_config(logger):
    config = OmegaConf.create({"logger": logger})
    OmegaConf.set_struct(config, True)
    return config


def test_resuming_in_the_same_folder_continues_the_same_run(tmp_path):
    (tmp_path / "other").mkdir()
    configs = [make_config(WANDB), make_config([CSV, WANDB]), make_config(WANDB)]
    for config, folder in zip(configs, ("", "", "other")):
        continue_wandb_run(config, tmp_path / folder, resume=True)

    first, second, other = configs[0].logger, configs[1].logger[1], configs[2].logger
    assert first.id == second.id != other.id
    assert first.save_dir == str(tmp_path)
    assert configs[1].logger[0] == CSV


def test_starting_again_is_a_new_run(tmp_path, monkeypatch):
    """Such as after an error before the first checkpoint."""
    first, second, other_gpu, resumed = [make_config(WANDB) for _ in range(4)]
    continue_wandb_run(first, tmp_path, resume=False)
    continue_wandb_run(second, tmp_path, resume=None)
    with monkeypatch.context() as patch:
        patch.setattr(rank_zero_only, "rank", 1)
        continue_wandb_run(other_gpu, tmp_path, resume=False)
    continue_wandb_run(resumed, tmp_path, resume=True)
    assert first.logger.id != second.logger.id == resumed.logger.id


@pytest.mark.parametrize(
    "logger", [None, True, CSV, WANDB | {"id": "mine", "save_dir": "."}, [WANDB, WANDB]]
)
def test_other_settings_are_kept(tmp_path, logger):
    config = make_config(logger)
    continue_wandb_run(config, tmp_path, resume=True)
    assert config == make_config(logger)
    assert not (tmp_path / "wandb_id").exists()


def test_run_name(tmp_path):
    """Including that WandbLogger accepts these settings."""
    from test_resuming import run

    logger = "+trainer.logger={_target_: lightning.pytorch.loggers.WandbLogger, name: '${run_name:}', offline: true}"
    code, log = run(tmp_path / "exp", logger)
    assert code == 0, log[-3000:]
    run_id = (tmp_path / "exp" / "wandb_id").read_text()
    folders = [path.name for path in (tmp_path / "exp" / "wandb").glob("offline-run-*")]
    assert len(folders) == 1 and folders[0].endswith(run_id)
