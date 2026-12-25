import pytest
import torch
from conftest import ToyModule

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
