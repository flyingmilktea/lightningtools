import math
from functools import partial
from typing import Any

import pytest
import torch
from conftest import ToyDataset, ToyModule
from omegaconf import OmegaConf

from lightningtools.trainer import BaseLightningModule, load_pretrained_module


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


def test_loss_without_gradient_skips_optimizer(fit):
    module: Any = ToyModule(("g", "d"), detach=("g",))
    before = {k: v.clone() for k, v in module.state_dict().items()}

    trainer = fit(module)

    assert torch.equal(before["g.weight"], module.g.weight)
    assert not torch.equal(before["d.weight"], module.d.weight)
    assert "train_g/loss" in trainer.callback_metrics


def test_validation_logging_survives_failed_inference(fit):
    def failing_forward(*args, **kwargs):
        raise RuntimeError("inference failed")

    module: Any = ToyModule(lr=0)
    module.forward = failing_forward
    module.log_eval = lambda *args: None

    trainer = fit(module, val=True)

    dataset = ToyDataset()
    data = torch.stack([dataset[i]["x"] for i in range(len(dataset))])
    expected = (module.g(data) ** 2).mean().item()
    assert trainer.callback_metrics["valid/loss"].item() == pytest.approx(expected)


def test_log_eval_receives_inference_pipeline_output(fit):
    outputs = []
    module: Any = ToyModule()
    module.log_eval = lambda batch, output, inference: outputs.append(inference)

    fit(module, val=True)

    assert len(outputs) == 1
    assert outputs[0]["y_g"].shape == (1, 1)


def test_get_method_resolver_is_registered():
    cfg = OmegaConf.create(
        {"fn": "${get_method:math.sqrt}"}, flags={"allow_objects": True}
    )

    assert cfg.fn is math.sqrt


class SingleOptimizerModule(ToyModule):
    configure_optimizers = BaseLightningModule.configure_optimizers


def test_single_optimizer_from_argument(fit):
    module: Any = SingleOptimizerModule()
    module.optimizer_fn = partial(torch.optim.SGD, lr=0.5)

    trainer = fit(module)

    assert trainer.optimizers[0].param_groups[0]["lr"] == 0.5


def test_optimizer_order_defaults_to_only_pipeline():
    module = ToyModule()
    model, lossfuncs = module.model_cfg, module.loss_cfg

    assert BaseLightningModule(model, lossfuncs).optimizer_idx_map == ["g"]


def test_optimizer_order_is_required_for_multiple_pipelines():
    module = ToyModule(("g", "d"))

    with pytest.raises(ValueError, match="optimizer_order"):
        BaseLightningModule(module.model_cfg, module.loss_cfg)
