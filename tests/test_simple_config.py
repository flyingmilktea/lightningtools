from functools import partial
from typing import Any

import pytest
import torch

from lightningtools.binding import BoundCall
from lightningtools.trainer import BaseLightningModule


def mean_square(y, scale=1.0):
    return (y**2 * scale).mean()


def make_simple_module(**overrides) -> Any:
    config: dict[str, Any] = {
        "model": torch.nn.Linear(4, 1),
        "inputs": {"input": "x"},
        "output": "y",
        "loss": {"mse": mean_square},
        "optimizer": partial(torch.optim.SGD, lr=0.01),
    }
    return BaseLightningModule(**(config | overrides))


def test_simple_module_trains_without_subclass(fit):
    module = make_simple_module()
    before = module.model.weight.clone()

    trainer = fit(module, val=True)

    assert trainer.global_step == 20
    assert not torch.equal(before, module.model.weight)
    assert "train_main/mse" in trainer.callback_metrics
    assert "valid/mse" in trainer.callback_metrics
    assert module({"x": torch.zeros(3, 4)})["y"].shape == (3, 1)


def test_loss_scale_and_inputs():
    module = make_simple_module(
        loss={"mse": {"fn": mean_square, "inputs": {"y": "x"}, "scale": 3}}
    )

    assert module.losses["val"](x=torch.full((2,), 2.0)) == {"mse": 12}


def test_loss_module_is_registered():
    loss = torch.nn.CrossEntropyLoss(weight=torch.ones(1))
    module = make_simple_module(
        loss={"ce": {"fn": loss, "inputs": {"input": "y", "target": "label"}}}
    )

    assert "loss_ce.weight" in module.state_dict()


def test_frozen_parameters_are_not_optimized():
    model = torch.nn.Linear(4, 1)
    model.bias.requires_grad = False
    module = make_simple_module(model=model)

    (config,) = module.configure_optimizers()
    assert config["optimizer"].param_groups[0]["params"] == [model.weight]


def test_missing_input_names_the_culprit():
    module = make_simple_module(inputs=None)

    with pytest.raises(KeyError, match=r"model needs \['input'\].*'x'"):
        module({"x": torch.zeros(1, 4)})


def test_keyword_only_arguments_are_bound():
    def fn(a, *, b=1):
        return a + b

    assert BoundCall("fn", fn, output="sum")(a=1, b=5, unused=0) == {"sum": 6}


@pytest.mark.parametrize(
    "overrides",
    [
        {"loss": None},
        {"loss": {"loss": mean_square}},
        {"lossfuncs": {}},
        {"optimizer_order": ["g"]},
        {"train_stage": "finetune"},
        {"model": {"modules": {}}},
    ],
)
def test_ambiguous_config_is_rejected(overrides):
    with pytest.raises(ValueError):
        make_simple_module(**overrides)
