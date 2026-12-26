import pickle
from typing import Any

import pytest
import torch
from conftest import ToyModule

from lightningtools.callbacks import DynamicWarmerScheduler
from lightningtools.lr_schedulers import NoamLR, ignore_pickled_optimizers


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


def make_module_with_weight(weight):
    module: Any = ToyModule()
    module.g.weight_factor = weight
    return module


def test_warmer_resumes_nested_attribute(fit, tmp_path):
    attribute = "g.weight_factor"
    module = make_module_with_weight(0.7)
    warmer = make_warmer(attribute)
    # without a value to monitor, the attribute stays as is
    warmer.monitor = "unused"
    fit(module, callbacks=[warmer]).save_checkpoint(tmp_path / "last.ckpt")

    resumed = make_module_with_weight(0)
    warmer = make_warmer(attribute)
    warmer.monitor = "unused"
    fit(resumed, callbacks=[warmer], ckpt_path=tmp_path / "last.ckpt")

    assert resumed.g.weight_factor == 0.7


def test_warmer_reads_old_checkpoints():
    module = make_module_with_weight(0)

    make_warmer("g.weight_factor").on_load_checkpoint(
        None, module, {"warmer/g.weight_factor": {"val": 0.7}}
    )

    assert module.g.weight_factor == 0.7


@pytest.mark.parametrize(
    ("mode", "low", "high"),
    [("increase_when_above", 0.5, 2.0), ("increase_when_below", 2.0, 0.5)],
)
def test_dynamic_warmer_mode(mode, low, high):
    warmer = DynamicWarmerScheduler("weight", "loss", 2.0, 0.5, 10, 0.1, mode=mode)

    assert warmer.get_value(1.0, 5, 0) == low
    assert warmer.get_value(1.0, 15, 0) == high


def test_dynamic_warmer_rejects_unknown_mode():
    with pytest.raises(ValueError, match="increase_when_above"):
        DynamicWarmerScheduler("weight", "loss", 2.0, 0.5, 10, 0.1, mode="up")


def test_former_import_paths_still_work():
    from lightningtools import scheduler, utils

    assert scheduler.DynamicWarmerScheduler is DynamicWarmerScheduler
    assert utils.NoamLR is NoamLR


@pytest.mark.skipif(
    not hasattr(torch.serialization, "get_unsafe_globals_in_checkpoint"),
    reason="older versions of torch load any object by default",
)
@pytest.mark.parametrize("optimizer_cls", [torch.optim.AdamW, torch.optim.SGD])
def test_resume_from_checkpoint_with_pickled_optimizer(
    fit, tmp_path, monkeypatch, optimizer_cls
):
    class Module(ToyModule):
        def configure_optimizers(self):
            optimizer = optimizer_cls(self.parameters(), lr=0.01)
            scheduler = {"scheduler": NoamLR(optimizer, 5), "interval": "step"}
            return [optimizer], [scheduler]

    path = tmp_path / "old.ckpt"
    with monkeypatch.context() as patch:
        # as it was before 0ed8fe3
        patch.setattr(NoamLR, "state_dict", lambda self: dict(self.__dict__))
        fit(Module()).save_checkpoint(path)
    with pytest.raises(pickle.UnpicklingError):
        torch.load(path)

    with ignore_pickled_optimizers(path):
        trainer = fit(Module(), ckpt_path=path, max_epochs=2)

    scheduler: Any = trainer.lr_scheduler_configs[0].scheduler
    assert scheduler.last_epoch == 40
    assert scheduler.optimizer is trainer.optimizers[0]
    trainer.save_checkpoint(tmp_path / "new.ckpt")
    torch.load(tmp_path / "new.ckpt")


class Unknown:
    pass


def test_other_objects_in_checkpoints_are_still_refused(tmp_path):
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.1)
    torch.save([optimizer, Unknown()], tmp_path / "x.ckpt")

    with (
        ignore_pickled_optimizers(tmp_path / "x.ckpt"),
        pytest.raises(pickle.UnpicklingError, match="Unknown"),
    ):
        torch.load(tmp_path / "x.ckpt", weights_only=True)
