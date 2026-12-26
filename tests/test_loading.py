import pickle
from typing import Any

import pytest
import torch
from conftest import ToyModule
from loguru import logger
from omegaconf import OmegaConf

from lightningtools import loading, trainer
from lightningtools.loading import ignore_pickled_optimizers, load_pretrained_module
from lightningtools.lr_schedulers import NoamLR


def test_load_pretrained_module_without_optimizer(fit, tmp_path):
    trained: Any = ToyModule()
    fit(trained).save_checkpoint(tmp_path / "last.ckpt")
    cfg = OmegaConf.create(
        {
            "last_ckpt": str(tmp_path / "last.ckpt"),
            "load_optimizer": False,
            "lightning_module": {
                "_target_": "conftest.ToyModule",
                "names": ["g"],
                "train_stage": "finetune",
                "activation": {"_target_": "torch.nn.Tanh"},
            },
        }
    )

    module: Any = load_pretrained_module(cfg)

    assert isinstance(module.activation, torch.nn.Tanh)
    assert torch.equal(module.g.weight, trained.g.weight)
    assert fit(module).global_step == 20


def make_pretrained_cfg(path, name):
    return OmegaConf.create(
        {
            "last_ckpt": str(path),
            "lightning_module": {"_target_": "conftest.ToyModule", "names": name},
        }
    )


def test_unmatched_weights_are_reported(fit, tmp_path):
    fit(ToyModule(("g",))).save_checkpoint(tmp_path / "last.ckpt")
    messages = []
    handler = logger.add(messages.append, format="{message}")

    load_pretrained_module(make_pretrained_cfg(tmp_path / "last.ckpt", ["g", "d"]))
    logger.remove(handler)

    assert "loaded 2 of 4 weights" in messages[0]
    assert "not in the checkpoint: ['d.bias', 'd.weight']" in messages[1]


def test_loading_no_weights_at_all_fails(fit, tmp_path):
    fit(ToyModule(("g",))).save_checkpoint(tmp_path / "last.ckpt")

    with pytest.raises(ValueError, match="none of the 2 weights"):
        load_pretrained_module(make_pretrained_cfg(tmp_path / "last.ckpt", ["other"]))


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


@pytest.mark.parametrize("name", ["build_module", "load_pretrained_module"])
def test_former_import_paths_still_work(name):
    assert getattr(trainer, name) is getattr(loading, name)
