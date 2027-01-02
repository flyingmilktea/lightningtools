"""Entries of `model` that are functions returning modules and methods."""

import copy
from functools import partial
from typing import Any

import pytest
import torch
from conftest import needs_export

from lightningtools.export import export_pipeline
from lightningtools.loading import build_module
from lightningtools.runtime import load
from lightningtools.trainer import BaseLightningModule


def build(size=3, factor=2):
    inner, outer = torch.nn.Linear(size, size), torch.nn.Linear(size, size)
    frozen = copy.deepcopy(inner).requires_grad_(False)

    def forward(x):
        return {"y": outer(inner(x)) * factor}

    def branch(x):  # torch.export cannot trace this
        return {"y": inner(x) * factor if x.sum() > 0 else outer(x)}

    def target(x):
        return {"target": frozen(x)}

    return {
        "modules": {"inner": inner, "outer": outer, "frozen": frozen},
        "methods": {"forward": forward, "branch": branch, "target": target},
    }


class Codec(torch.nn.Linear):
    def encode(self, x):
        return {"y": self(x) * 2 if x.sum() > 0 else self(x)}


def make_module(model: Any = None, **overrides) -> Any:
    config: dict[str, Any] = {
        "pipeline": [{"module": "net"}, {"module": "net", "fn": "target"}],
        "loss": {"mse": lambda y, target: (y - target).pow(2).mean()},
        "optimizer": partial(torch.optim.SGD, lr=0.1),
    }
    return BaseLightningModule(model or {"net": build()}, **(config | overrides))


def test_modules_keep_their_own_names():
    module = make_module({"net": build(), "other": torch.nn.Linear(3, 3)})

    names = {name.split(".")[0] for name in module.state_dict()}
    assert names == {"inner", "outer", "frozen", "other"}
    assert [x.name for x in module.pipelines["main"].nodes] == ["net", "net.target"]


def test_params_cover_all_modules():
    optimizer = {k: v for k, v in make_optimizer().items() if k != "params"}
    module = make_module(
        {"net": build(), "critic": torch.nn.Linear(3, 1)},
        pipeline=None,
        loss=None,
        optimizer=None,
        optimizers={
            "g": optimizer | {"params": ["net"]},
            "d": optimizer | {"params": ["critic"]},
        },
    )

    expected = [*module.inner.parameters(), *module.outer.parameters()]
    trained = [p for p in module.param_groups["g"] if p.requires_grad]
    assert list(map(id, trained)) == list(map(id, expected))


def make_optimizer():
    return {
        "params": ["net"],
        "pipeline": [{"module": "net"}],
        "loss": {"a": lambda y: y.mean()},
        "optimizer": partial(torch.optim.SGD, lr=0.1),
    }


def test_frozen_copy_is_not_trained(fit):
    module = make_module({"net": build(size=4)})
    before = copy.deepcopy(module.state_dict())
    data: Any = [{"x": torch.randn(4)} for _ in range(4)]

    fit(module, torch.utils.data.DataLoader(data, batch_size=2), max_epochs=1)

    changed = {k for k, v in module.state_dict().items() if not v.equal(before[k])}
    assert changed == {
        f"{x}.{y}" for x in ("inner", "outer") for y in ("weight", "bias")
    }


def test_single_constructor():
    """Like a single module, it needs no name and no pipeline."""
    module = make_module(build(), pipeline=None, loss={"a": lambda y: y.mean()})

    x = torch.ones(1, 3)
    assert torch.equal(module({"x": x})["y"], module.outer(module.inner(x)) * 2)


def test_compile_covers_all_modules():
    module = make_module(compile=["net"])
    assert list(module.compile_options) == ["inner", "outer", "frozen"]


def without_forward():
    result = build()
    del result["methods"]["forward"]
    return result


@pytest.mark.parametrize(
    ("model", "error"),
    [
        ({"net": build() | {"buffers": {}}}, "`buffers` of net is not supported"),
        ({"net": build() | {"method": {}}}, "did you mean `methods`"),
        (
            {"net": build(), "b": build()},
            r"\['frozen', 'inner', 'outer'\] of b are also",
        ),
        ({"net": {"modules": {"a": torch.ones(1)}}}, r"\['a'\] in `model` have to be"),
        ({"net": build}, r"\['net'\] in `model` have to be modules, or functions"),
        (
            {"net": without_forward()},
            r"no method `forward`, set fn to one of \['branch'",
        ),
    ],
)
def test_mistakes_are_explained(model, error):
    with pytest.raises(ValueError, match=error):
        make_module(model)


def test_misspelled_method_is_suggested():
    with pytest.raises(ValueError, match="no method `targt`, did you mean `target`"):
        make_module(pipeline=[{"module": "net", "fn": "targt"}])


@needs_export
@pytest.mark.parametrize("kind", ["constructor", "module"])
def test_fallback_builds_it_again(tmp_path, kind):
    name, model, config = {
        "constructor": ("net.branch", build(3, 5), {"_target_": "build", "factor": 5}),
        "module": (
            "net.encode",
            Codec(3, 3),
            {"_target_": "Codec", "in_features": 3, "out_features": 3},
        ),
    }[kind]
    config["_target_"] = f"test_constructors.{config['_target_']}"
    nodes = [{"module": "net", "fn": name.split(".")[1]}]
    module = make_module({"net": model}, pipeline=nodes, loss={"a": lambda y: y})
    example = {"x": torch.ones(2, 3)}
    with pytest.raises(Exception):  # noqa: B017, depends on the version of torch
        export_pipeline(module, example, tmp_path / "deploy")

    export_pipeline(
        module, example, tmp_path / "deploy", fallback=[name], configs={"net": config}
    )

    pipeline = load(tmp_path / "deploy")
    for x in (torch.ones(2, 3), -torch.ones(2, 3)):
        with torch.no_grad():
            expected = module({"x": x})["y"]
        torch.testing.assert_close(pipeline(x=x)["y"], expected)


def build_noisy():
    layer = torch.nn.Linear(3, 3)
    return {
        "modules": {"layer": layer},
        "methods": {"sample": lambda x: {"y": layer(x) + torch.randn_like(x)}},
    }


@needs_export
def test_fallback_of_a_model_with_noise(tmp_path):
    # building it again draws random weights, which must not change the noise it is checked with
    nodes = [{"module": "net", "fn": "sample"}]
    module = make_module(
        {"net": build_noisy()}, pipeline=nodes, loss={"a": lambda y: y}
    )
    export_pipeline(
        module,
        {"x": torch.ones(2, 3)},
        tmp_path / "deploy",
        fallback=["net.sample"],
        configs={"net": {"_target_": "test_constructors.build_noisy"}},
    )


def test_target_network_is_not_refreshed_in_validation(load_config):
    module: Any = build_module(load_config("target_network"))
    torch.nn.init.zeros_(module.encoder.weight)
    for is_training in (False, True):
        module.train(is_training)
        module.pipelines["main"](
            image=torch.randn(2, module.encoder.in_features), step=0
        )
        refreshed = torch.equal(module.encoder_copy.weight, module.encoder.weight)
        assert refreshed == is_training
