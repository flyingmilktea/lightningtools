import traceback
from functools import partial
from typing import Any

import pytest
import torch
from conftest import needs_cache_export, needs_export
from hydra.utils import instantiate
from omegaconf import OmegaConf

from lightningtools import samplers
from lightningtools.export import (
    describe_sampler,
    export_pipeline,
    get_example,
    get_model_configs,
    load_module,
)
from lightningtools.runtime import call_sampler, load
from lightningtools.trainer import BaseLightningModule

pytestmark = needs_export


class Velocity(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Linear(4 + 3 + 1, 4)
        self.dropout = torch.nn.Dropout(0.5)

    def forward(self, x, t, condition):
        return self.dropout(self.net(torch.cat([x, condition, t[:, None]], 1)))


class LanguageModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(20, 8)
        self.out = torch.nn.Linear(8, 20)

    def forward(self, tokens):
        return self.out(self.embedding(tokens).cumsum(1))


def make_flow_module():
    encoder = {"module": "encoder", "inputs": {"input": "text"}, "output": "condition"}
    return BaseLightningModule(
        {
            "encoder": torch.nn.Linear(5, 3),
            "velocity": Velocity(),
            "decoder": torch.nn.Linear(4, 6),
            "discriminator": torch.nn.Linear(6, 777),
        },
        pipeline=[encoder],
        inference=[
            encoder,
            {
                "module": "velocity",
                "output": "velocity",
                "sampler": partial(samplers.euler, steps=4),
            },
            {"module": "decoder", "inputs": {"input": "sample"}, "output": "wav"},
        ],
        loss={"unused": lambda **kwargs: 0},
    )


def make_simple_module(model, **kwargs):
    return BaseLightningModule(
        model, loss={"unused": lambda **kwargs: 0}, output="y", **kwargs
    )


def flow_inputs(batch):
    return {"text": torch.randn(batch, 5), "noise": torch.randn(batch, 4)}


def test_flow_matching_pipeline(tmp_path):
    module = make_flow_module()
    export_pipeline(module, flow_inputs(2), tmp_path / "deploy")
    pipeline = load(tmp_path / "deploy")

    inputs = flow_inputs(7)
    for steps in ({}, {"steps": 11}):
        module.get_inference_pipeline().nodes[1].sampler = partial(
            samplers.euler, **({"steps": 4} | steps)
        )
        with torch.no_grad():
            expected = module(inputs)["wav"]
        torch.testing.assert_close(pipeline(**inputs, settings=steps)["wav"], expected)


def test_only_used_weights_are_exported(tmp_path):
    export_pipeline(make_flow_module(), flow_inputs(2), tmp_path / "deploy")

    weights = {
        file.stem: set(torch.export.load(file).state_dict)
        for file in (tmp_path / "deploy").glob("*.pt2")
    }
    assert weights == {
        "0_encoder": {"weights.encoder.weight", "weights.encoder.bias"},
        "1_velocity": {"weights.velocity.net.weight", "weights.velocity.net.bias"},
        "2_decoder": {"weights.decoder.weight", "weights.decoder.bias"},
    }


@pytest.mark.parametrize("temperature", [0, 1.0])
def test_autoregressive_pipeline(tmp_path, temperature):
    module = BaseLightningModule(
        LanguageModel(),
        output="logits",
        loss={"unused": lambda **kwargs: 0},
        sampler=partial(
            samplers.autoregressive, max_new_tokens=10, temperature=temperature
        ),
    )
    example = {"prompt": torch.randint(20, (2, 5))}
    export_pipeline(module, example, tmp_path / "deploy", {"tokens": [0, 1]})

    prompt = torch.randint(20, (3, 8))
    torch.manual_seed(0)
    with torch.no_grad():
        expected = module({"prompt": prompt})["sample"]
    torch.manual_seed(0)
    actual = load(tmp_path / "deploy")(prompt=prompt)["sample"]

    assert actual.shape == (3, 18)
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a gpu")
def test_load_to_gpu(tmp_path):
    export_pipeline(make_flow_module(), flow_inputs(2), tmp_path / "deploy")
    inputs = flow_inputs(3)

    expected = load(tmp_path / "deploy")(**inputs)["wav"]
    actual = load(tmp_path / "deploy", device="cuda")(
        **{k: v.cuda() for k, v in inputs.items()}
    )["wav"]

    assert actual.device.type == "cuda"
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-5)


def test_missing_input_is_reported(tmp_path):
    export_pipeline(make_flow_module(), flow_inputs(2), tmp_path / "deploy")

    with pytest.raises(KeyError, match=r"encoder needs \['text'\]"):
        load(tmp_path / "deploy")(noise=torch.randn(2, 4))


class FixedBatch(torch.nn.Module):
    def forward(self, x):
        return x * 2 if len(x) == 2 else x


class Random(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        # traced value is baked in, so results differ from the first call
        self.calls += 1
        return x * self.calls


@pytest.mark.parametrize(
    ("model", "error"),
    [
        (FixedBatch(), "marked .* as dynamic|Constraints violated"),
        (Random(), "different results"),
    ],
)
def test_wrong_export_leaves_nothing_behind(tmp_path, model, error):
    with pytest.raises(Exception, match=error):
        export_pipeline(
            make_simple_module(model), {"x": torch.randn(2, 3)}, tmp_path / "deploy"
        )

    assert list(tmp_path.iterdir()) == []


def test_existing_folder_is_not_overwritten(tmp_path):
    (tmp_path / "notes.txt").touch()

    with pytest.raises(FileExistsError):
        export_pipeline(make_flow_module(), flow_inputs(2), tmp_path)


def test_sampler_has_to_be_importable(tmp_path):
    module = make_simple_module(
        torch.nn.Linear(3, 3), inputs={"input": "x"}, sampler=lambda network, x: x
    )

    with pytest.raises(ValueError, match="importable"):
        export_pipeline(module, {"x": torch.randn(2, 3)}, tmp_path / "deploy")


def test_euler_integrates_constant_velocity():
    def network(x, t, target) -> Any:
        return {"velocity": target}

    sample = samplers.euler(network, torch.zeros(2, 3), 5, target=torch.ones(2, 3))

    torch.testing.assert_close(sample, torch.ones(2, 3))


def test_autoregressive_stops_at_eos():
    def network(tokens):
        # counts up from the last token
        return {"logits": torch.nn.functional.one_hot(tokens + 1, 10).float()}

    sequence = samplers.autoregressive(network, torch.tensor([[1], [3]]), eos=5)

    assert sequence.tolist() == [[1, 2, 3, 4, 5], [3, 4, 5, 5, 5]]


def test_sampler_from_config():
    sampler = instantiate(
        {
            "_target_": "lightningtools.samplers.euler",
            "_partial_": True,
            "steps": 4,
        }
    )

    assert describe_sampler(sampler) == {
        "target": "lightningtools.samplers.euler",
        "kwargs": {"steps": 4},
    }


def test_example_from_config():
    cfg = OmegaConf.create(
        "{prompt: {_target_: torch.randint, high: 100, size: [2, 5]}}"
    )

    example = get_example(OmegaConf.create(), OmegaConf.create({"example": cfg}))

    assert example["prompt"].shape == (2, 5)
    assert example["prompt"].dtype == torch.int64


class CachedLanguageModel(torch.nn.Module):
    """One attention layer. cache has keys and values of all tokens so far."""

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(20, 8)
        self.attention = torch.nn.Linear(8, 24)
        self.out = torch.nn.Linear(8, 20)

    def forward(self, tokens, cache=None):
        query, key, value = self.attention(self.embedding(tokens)).chunk(3, -1)
        if cache is not None:
            key = torch.cat([cache[0], key], 1)
            value = torch.cat([cache[1], value], 1)
        new, total = query.shape[1], key.shape[1]
        mask = torch.ones(new, total, dtype=torch.bool, device=query.device)
        mask = mask.tril(total - new)
        scores = (query @ key.transpose(1, 2)).masked_fill(~mask, -1e9)
        logits = self.out(scores.softmax(-1) @ value)
        return {"logits": logits, "cache": [key, value]}


def make_language_module(cache, **sampler_kwargs):
    torch.manual_seed(0)
    return BaseLightningModule(
        CachedLanguageModel(),
        loss={"unused": lambda **kwargs: 0},
        sampler=partial(samplers.autoregressive, cache=cache, **sampler_kwargs),
    )


CACHE_DIMS = {"tokens": [0, 1], "cache": [0, 1]}


@needs_cache_export
def test_autoregressive_with_cache(tmp_path):
    module = make_language_module("cache", max_new_tokens=6)
    example = {"prompt": torch.randint(20, (2, 5))}
    export_pipeline(module, example, tmp_path / "deploy", CACHE_DIMS)
    pipeline = load(tmp_path / "deploy")

    for shape in ((3, 8), (4, 2), (3, 8)):
        prompt = torch.randint(20, shape)
        with torch.no_grad():
            expected = make_language_module(None, max_new_tokens=9)({"prompt": prompt})
        actual = pipeline(prompt=prompt, settings={"max_new_tokens": 9})["sample"]
        assert torch.equal(actual, expected["sample"])


def test_forgotten_cache_dimension_fails_on_export(tmp_path):
    module = make_language_module("cache", max_new_tokens=6)
    example = {"prompt": torch.randint(20, (2, 5))}

    with pytest.raises(Exception, match="dynamic|Expected input at"):
        export_pipeline(module, example, tmp_path / "deploy", {"tokens": [0, 1]})
    assert list(tmp_path.iterdir()) == []


def test_cache_missing_from_example_is_not_ignored(tmp_path):
    module = make_language_module("cache", max_new_tokens=1)
    example: Any = {"prompt": torch.randint(20, (2, 5))}
    export_pipeline(module, example, tmp_path / "deploy", CACHE_DIMS)

    with pytest.raises(ValueError, match=r"exported without \['cache'\]"):
        load(tmp_path / "deploy")(**example, settings={"max_new_tokens": 2})


class DataDependent(torch.nn.Module):
    """torch.export cannot trace the branch."""

    def __init__(self, size, scales):
        super().__init__()
        self.linear = torch.nn.Linear(size, size)
        self.scales = scales

    def forward(self, x):
        if x.sum() > 0:
            return self.linear(x) * self.scales[0]
        return self.linear(x) * self.scales[1]


def double(y):
    return y * 2 if y.sum() > 0 else y


MODEL_CONFIG = {"_target_": "test_export.DataDependent", "size": 3, "scales": [2, 3]}


def make_data_dependent_module():
    return BaseLightningModule(
        {"net": DataDependent(3, [2, 3])},
        pipeline=[
            {"module": "net", "output": "y"},
            {"fn": double, "output": "z"},
        ],
        loss={"unused": lambda **kwargs: 0},
    )


def test_fallback_to_weights(tmp_path):
    module = make_data_dependent_module()
    example = {"x": torch.randn(2, 3)}
    with pytest.raises(Exception) as error:
        export_pipeline(module, example, tmp_path / "deploy")
    assert "export.fallback: [net]" in "".join(traceback.format_exception(error.value))

    export_pipeline(
        module,
        example,
        tmp_path / "deploy",
        fallback=["net", "double"],
        configs={"net": MODEL_CONFIG},
    )

    pipeline = load(tmp_path / "deploy")
    for x in (torch.ones(4, 3), -torch.ones(4, 3)):
        with torch.no_grad():
            expected = module({"x": x})["z"]
        torch.testing.assert_close(pipeline(x=x)["z"], expected)


def halve(module, x):
    return module(x) / 2 if x.sum() > 0 else module(x)


def test_fallback_of_a_function_that_takes_the_module(tmp_path):
    module = BaseLightningModule(
        {"net": DataDependent(3, [2, 3])},
        pipeline=[{"module": "net", "fn": "test_export.halve", "output": "y"}],
        loss={"unused": lambda **kwargs: 0},
    )
    x = torch.ones(2, 3)

    export_pipeline(
        module, {"x": x}, tmp_path / "deploy", None, ["net"], {"net": MODEL_CONFIG}
    )

    with torch.no_grad():
        expected = module({"x": x})["y"]
    torch.testing.assert_close(load(tmp_path / "deploy")(x=x)["y"], expected)


@pytest.mark.parametrize(
    ("fallback", "error"), [(["net"], "needs its config"), (["typo"], "not one of")]
)
def test_fallback_mistakes(tmp_path, fallback, error):
    with pytest.raises(ValueError, match=error):
        export_pipeline(
            make_data_dependent_module(),
            {"x": torch.randn(2, 3)},
            tmp_path / "deploy",
            fallback=fallback,
        )


def test_model_configs():
    cfg = OmegaConf.create({"model": MODEL_CONFIG})
    assert get_model_configs(cfg) == {"model": MODEL_CONFIG}
    cfg = OmegaConf.create({"lightning_module": {"model": {"net": MODEL_CONFIG}}})
    assert get_model_configs(cfg) == {"net": MODEL_CONFIG}


def test_load_module_averages_checkpoints(tmp_path):
    cfg = OmegaConf.create(
        {
            "model": {
                "_target_": "torch.nn.Linear",
                "in_features": 1,
                "out_features": 1,
            },
            "inputs": {"input": "x"},
            "output": "y",
            "loss": {"l1": {"fn": "torch.nn.functional.l1_loss"}},
        }
    )
    weights = {"model.weight": torch.ones(1, 1), "model.bias": torch.ones(1)}
    for step in (1, 3):
        torch.save(
            {
                "global_step": step,
                "state_dict": {k: v * step for k, v in weights.items()},
                "pytorch-lightning_version": "2.6.0",
            },
            tmp_path / f"epoch={step}.ckpt",
        )

    def value(cfg, **export_cfg):
        module: Any = load_module(cfg.copy(), OmegaConf.create(export_cfg))
        return module.model.bias.item()

    pattern = f"{tmp_path}/epoch=*.ckpt"
    assert value(cfg, checkpoints=pattern) == 2
    assert value(cfg, checkpoints=pattern, decay=0.25) == 2.5
    assert value(OmegaConf.merge(cfg, {"last_ckpt": f"{tmp_path}/epoch=3.ckpt"})) == 3
    with pytest.raises(ValueError, match="only"):
        value(cfg, checkpoints=f"{tmp_path}/epoch=1.ckpt", decay=0.5)
    with pytest.raises(ValueError, match="last_ckpt"):
        value(cfg)


@pytest.mark.parametrize("steps", [9, torch.tensor([9, 9])])
def test_batch_does_not_change_settings_of_samplers(tmp_path, steps):
    module, inputs = make_flow_module().eval(), flow_inputs(2)
    batch: Any = inputs | {"steps": steps, "state": inputs["text"]}
    with torch.no_grad():
        expected = module(inputs)["wav"]
        torch.testing.assert_close(module(batch)["wav"], expected)

    export_pipeline(module, batch, tmp_path / "deploy")
    pipeline = load(tmp_path / "deploy")
    with pytest.warns(UserWarning, match="`steps` is also a setting"):
        actual = pipeline(**batch)["wav"]
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("steps", [9, torch.tensor(9)])
def test_settings_of_exported_samplers_can_be_changed(tmp_path, steps):
    module, inputs = make_flow_module().eval(), flow_inputs(2)
    export_pipeline(module, inputs, tmp_path / "deploy")
    pipeline = load(tmp_path / "deploy")
    node = module.get_inference_pipeline().nodes[1]
    node.sampler = partial(samplers.euler, steps=9)
    with torch.no_grad():
        expected = module(inputs)["wav"]

    actual = pipeline(**inputs, settings={"steps": steps})["wav"]

    torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="'step'.* are not settings"):
        pipeline(**inputs, settings={"step": 9})


def test_input_cannot_be_called_settings(tmp_path):
    with pytest.raises(ValueError, match="rename that input"):
        export_pipeline(make_flow_module(), {"settings": 1}, tmp_path / "deploy")


@pytest.mark.parametrize("name", ["tokens", "eos", "cache"])
def test_autoregressive_with_names_of_settings_in_batch(name):
    def network(tokens):
        return {"logits": torch.nn.functional.one_hot(tokens + 1, 10).float()}

    sampler = partial(samplers.autoregressive, max_new_tokens=2)
    batch = {"prompt": torch.tensor([[1], [1]]), name: torch.tensor([[7], [7]])}

    sample = call_sampler(sampler, network, batch)["sample"]
    assert sample.tolist() == [[1, 2, 3], [1, 2, 3]]


class OwnSampler:
    def __call__(self, network, noise):
        return network(x=noise)


def test_sampler_that_is_an_object_is_explained():
    with pytest.raises(ValueError, match="OwnSampler is an object, but only functions"):
        describe_sampler(OwnSampler())


def test_example_without_validation_data():
    cfg = OmegaConf.create({"data": {"train": {"_target_": "conftest.ToyDataset"}}})

    with pytest.raises(ValueError, match="no validation data. Set `export.example`"):
        get_example(cfg, OmegaConf.create())


def test_module_named_like_a_method_of_dicts(tmp_path):
    module: Any = BaseLightningModule(
        {"update": torch.nn.Linear(4, 3)},
        pipeline=[{"module": "update", "inputs": {"input": "x"}, "output": "y"}],
        loss={"l": lambda y: y.mean()},
    )
    assert len(module.param_groups["main"]) == 2
    export_pipeline(module, {"x": torch.randn(2, 4)}, tmp_path / "deploy")

    x = torch.randn(5, 4)
    actual = load(tmp_path / "deploy")(x=x)["y"]
    torch.testing.assert_close(actual, module.update(x).detach())
