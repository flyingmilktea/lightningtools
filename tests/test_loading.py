import functools
import pickle
from typing import Any

import pytest
import torch
from conftest import ToyModule
from loguru import logger
from omegaconf import OmegaConf

from lightningtools.cli import check_names
from lightningtools.loading import (
    average_checkpoints,
    build_module,
    create,
    find_checkpoints,
    ignore_pickled_optimizers,
    load_pretrained_module,
    split_module_config,
)
from lightningtools.lr_schedulers import NoamLR


def test_load_pretrained_module_without_optimizer(fit, tmp_path):
    trained: Any = ToyModule()
    fit(trained).save_checkpoint(tmp_path / "last.ckpt")
    cfg = OmegaConf.create(
        {
            "last_ckpt": str(tmp_path / "last.ckpt"),
            "lightning_module": {
                "_target_": "conftest.ToyModule",
                "names": ["g"],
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
        pytest.raises(pickle.UnpicklingError, match="Unknown|Re-running `torch.load`"),
    ):
        torch.load(tmp_path / "x.ckpt", weights_only=True)


def save_weights(path, step, value, dtype=torch.float32, **extra):
    weights = {"w": torch.full((2,), value, dtype=dtype), "count": torch.tensor(step)}
    torch.save({"global_step": step, "state_dict": weights} | extra, path)
    return str(path)


def test_average_checkpoints(tmp_path):
    # 10 comes before 9 in the order of names
    paths = [
        save_weights(tmp_path / "step=10.ckpt", 10, 6.0),
        save_weights(tmp_path / "step=8.ckpt", 8, 0.0),
        save_weights(tmp_path / "step=9.ckpt", 9, 3.0),
        save_weights(tmp_path / "last.ckpt", 10, 6.0),  # must not count twice
    ]

    equal = average_checkpoints(paths)
    moving = average_checkpoints(paths, decay=0.5)

    assert equal["w"].tolist() == [3, 3]
    assert moving["w"].tolist() == [3.75, 3.75]  # (0 / 2 + 3 / 2) / 2 + 6 / 2
    assert equal["count"] == moving["count"] == 10


def test_average_checkpoints_keeps_half_precision_exact(tmp_path):
    paths = [
        save_weights(tmp_path / f"{i}.ckpt", i, 1 + i / 1024, torch.float16)
        for i in range(5)
    ]

    weights = average_checkpoints(paths)["w"]

    assert weights.dtype == torch.float16
    assert weights.tolist() == [1 + 2 / 1024] * 2


def test_average_checkpoints_can_use_regular_weights(tmp_path):
    regular = {"w": torch.ones(2)}
    path = save_weights(tmp_path / "a.ckpt", 1, 5.0, current_model_state=regular)

    assert average_checkpoints([path])["w"].tolist() == [5, 5]
    assert average_checkpoints([path], regular=True)["w"].tolist() == [1, 1]
    with pytest.raises(ValueError, match="were not averaged"):
        path = save_weights(tmp_path / "b.ckpt", 1, 5.0)
        average_checkpoints([path], regular=True)


def test_average_checkpoints_rejects_mistakes(tmp_path):
    first = save_weights(tmp_path / "a.ckpt", 1, 5.0)
    other = tmp_path / "b.ckpt"
    torch.save({"global_step": 2, "state_dict": {"x": torch.ones(2)}}, other)

    with pytest.raises(ValueError, match=r"b.ckpt has other weights.*'w', 'x'"):
        average_checkpoints([first, str(other)])
    with pytest.raises(ValueError, match="decay"):
        average_checkpoints([first], decay=1)


def test_find_checkpoints(tmp_path):
    paths = [save_weights(tmp_path / f"epoch={i}.ckpt", i, 1.0) for i in range(2)]

    assert find_checkpoints(f"{tmp_path}/epoch=*.ckpt") == paths
    assert find_checkpoints([paths[1], f"{tmp_path}/*.ckpt"]) == paths[::-1]
    with pytest.raises(ValueError, match="no checkpoint matches"):
        find_checkpoints(f"{tmp_path}/step=*.ckpt")


class ScaledSampler:
    def __init__(self, scale):
        self.scale = scale

    def __call__(self, network, x):
        return network(x=x) * self.scale


def make_adam(lr):
    return functools.partial(torch.optim.Adam, lr=lr)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "optimizer",
    [
        {"_target_": "torch.optim.Adam", "lr": "${lr}"},
        {"_target_": "torch.optim.Adam", "_partial_": True, "lr": 0.5},
        {"_target_": "test_loading.make_adam", "_partial_": False, "lr": 0.5},
        "${shared}",
    ],
)
def test_optimizer_with_and_without_partial(optimizer, nested):
    module = {
        "model": {"_target_": "torch.nn.Linear", "in_features": 4, "out_features": 4},
        "output": "y",
        "loss": {"l": {"fn": "torch.mean", "inputs": {"input": "y"}}},
        "optimizer": optimizer,
    }
    cfg = {"lightning_module": module} if nested else module
    shared = {"_target_": "torch.optim.Adam", "lr": "${lr}"}

    built = build_module(OmegaConf.create(cfg | {"lr": 0.5, "shared": shared}))

    created = built.optimizer_configs["main"].optimizer(built.parameters())
    assert isinstance(created, torch.optim.Adam)
    assert created.defaults["lr"] == 0.5


def test_sampler_that_is_a_class_is_created():
    sampler = {"_target_": "test_loading.ScaledSampler", "scale": 2}

    (node,) = create(
        "inference", OmegaConf.create([{"module": "a", "sampler": sampler}])
    )

    assert node["sampler"].scale == 2


MODULE_IN_ONE_PLACE = """
model: {name: a group of the project}
lightning_module:
  model: {_target_: torch.nn.Linear, in_features: 4, out_features: 1}
  inputs: {input: x}
  output: y
  loss: {l: {fn: torch.abs, inputs: {input: y}}}
"""


def test_settings_of_the_module_in_two_places():
    cfg: Any = OmegaConf.create(MODULE_IN_ONE_PLACE)
    module: Any = build_module(cfg)
    assert module.model.in_features == 4

    cfg.print_results = True
    cfg.metrics = {"m": "torch.numel"}
    with pytest.raises(ValueError, match=r"\['metrics', 'print_results'\] at the top"):
        build_module(cfg)


def test_misspelled_setting_next_to_a_complete_module():
    cfg: Any = OmegaConf.create(MODULE_IN_ONE_PLACE)
    cfg.losses = {}  # close to `loss`, which would not be used here either
    check_names(cfg)

    cfg.traner = {}
    with pytest.raises(ValueError, match="did you mean `trainer`"):
        check_names(cfg)


@pytest.mark.parametrize("path", ["${loss}", "${..loss}", "${oc.select:loss}"])
def test_top_level_settings_can_be_referred_to(path):
    text = """
    model: {_target_: torch.nn.Linear, in_features: 4, out_features: 1}
    loss: {l: torch.sum}
    other: {metrics: 1}
    metrics: {}
    lightning_module:
        model: ${model}
        inputs: {input: x}
        output: input
        loss: PATH
        unrelated: ${other.metrics}
    """
    cfg: Any = OmegaConf.create(text.replace("PATH", path))

    with pytest.raises(ValueError, match=r"^\['metrics'\] at the top level"):
        split_module_config(cfg)
    del cfg["metrics"]
    assert "l" in split_module_config(cfg)[1]["loss"]
