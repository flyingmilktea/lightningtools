import pytest
import torch
from conftest import ToyModule


@pytest.mark.parametrize("names", [("g",), ("g", "d")])
def test_fit_updates_every_optimizer(fit, names):
    module = ToyModule(names)
    before = {k: v.clone() for k, v in module.state_dict().items()}

    trainer = fit(module, val=True)

    assert trainer.global_step == 20
    for name, weight in module.state_dict().items():
        assert not torch.equal(before[name], weight), name
    for name in names:
        assert f"train_{name}/loss" in trainer.callback_metrics
    assert "valid/loss" in trainer.callback_metrics


def test_resume_from_checkpoint(fit, tmp_path):
    trainer = fit(ToyModule())
    trainer.save_checkpoint(tmp_path / "last.ckpt")

    resumed = fit(ToyModule(), ckpt_path=tmp_path / "last.ckpt", max_epochs=2)

    assert resumed.global_step == 40
