from typing import Any

import pytest
import torch
from conftest import ToyModule

from lightningtools.scheduler import DynamicWarmerScheduler
from lightningtools.utils import NoamLR


def test_step_schedulers_follow_their_optimizer(fit):
    trainer = fit(
        ToyModule(
            ("g", "d"),
            configure_schedulers=lambda optimizers: [
                {"scheduler": NoamLR(optimizers[0], 5), "interval": "step"},
                {
                    "scheduler": NoamLR(optimizers[1], 5),
                    "interval": "step",
                    "frequency": 2,
                },
            ],
        )
    )

    # 20 batches alternate between 2 optimizers
    schedulers = [config.scheduler for config in trainer.lr_scheduler_configs]
    assert [scheduler.last_epoch for scheduler in schedulers] == [10, 5]
    assert trainer.optimizers[1].param_groups[0]["lr"] == pytest.approx(0.01)


def test_epoch_schedulers_step_once_per_epoch(fit):
    trainer = fit(
        ToyModule(
            configure_schedulers=lambda optimizers: [
                torch.optim.lr_scheduler.StepLR(optimizers[0], 1, gamma=0.1)
            ]
        ),
        max_epochs=2,
    )

    assert trainer.optimizers[0].param_groups[0]["lr"] == pytest.approx(0.0001)


def test_plateau_schedulers_are_left_to_subclass(fit):
    def configure_schedulers(optimizers):
        return [torch.optim.lr_scheduler.ReduceLROnPlateau(optimizers[0])]

    trainer = fit(ToyModule(configure_schedulers=configure_schedulers), val=True)

    assert trainer.lr_scheduler_configs[0].scheduler.last_epoch == 0


def test_resume_with_noam_lr(fit, tmp_path):
    def configure_schedulers(optimizers):
        return [{"scheduler": NoamLR(optimizers[0], 5), "interval": "step"}]

    trainer = fit(ToyModule(configure_schedulers=configure_schedulers))
    trainer.save_checkpoint(tmp_path / "last.ckpt")

    resumed = fit(
        ToyModule(configure_schedulers=configure_schedulers),
        ckpt_path=tmp_path / "last.ckpt",
        max_epochs=2,
    )

    scheduler: Any = resumed.lr_scheduler_configs[0].scheduler
    assert scheduler.last_epoch == 40
    assert scheduler.optimizer is resumed.optimizers[0]


def make_warmer(attribute) -> Any:
    return DynamicWarmerScheduler(
        attribute,
        monitor="loss",
        increase_rate=2,
        decay_rate=0.5,
        threshold=1,
        init_value=0.1,
    )


def test_warmer_falls_back_to_init_value():
    module: Any = torch.nn.Module()

    make_warmer("weight").on_load_checkpoint(None, module, {})

    assert module.weight == 0.1


def test_warmer_restores_nested_attribute():
    module: Any = torch.nn.Module()
    sub: Any = torch.nn.Module()
    module.sub = sub
    sub.weight = 0.7
    warmer: Any = make_warmer("sub.weight")
    checkpoint = {}
    warmer.on_save_checkpoint(None, module, checkpoint)
    sub.weight = 0

    warmer.on_load_checkpoint(None, module, checkpoint)

    assert sub.weight == 0.7
