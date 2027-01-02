"""The config form: every use case in examples/recipes, and the rules."""

import json
import re
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import hydra
import pytest
import torch
from conftest import find_project, needs_export, needs_save_on_exception, project_env
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import ModelCheckpoint
from loguru import logger
from omegaconf import OmegaConf

from lightningtools.binding import MissingInputError
from lightningtools.cli import (
    adapt_override,
    adapt_overrides,
    build_data,
    build_trainer,
    check_config,
    check_names,
)
from lightningtools.export import export_pipeline, load_module
from lightningtools.loading import build_module, load_pretrained_module
from lightningtools.runtime import load
from lightningtools.stages import drop_arguments, drop_replaced_arguments
from lightningtools.trainer import (
    BaseLightningModule,
    first_sample,
)


def train(fit, cfg, **kwargs):
    torch.manual_seed(0)
    module: Any = build_module(cfg)
    trainer = fit(module, datamodule=build_data(cfg), log_every_n_steps=1, **kwargs)
    return module, trainer


# names of metrics besides the total, and output of inference
CASES = {
    "classifier": ({"train/ce", "train/accuracy"}, "logits", (3, 4)),
    "scheduler": ({"train/ce", "train/accuracy"}, "logits", (3, 4)),
    "target_network": ({"train/mse", "train/similar"}, "reconstruction", (3, 4)),
    "data_nodes": ({"train/ce"}, "logits", (3, 4)),
    "chain": ({"train/mse"}, "reconstruction", (3, 4)),
    "flow_matching": ({"train/mse"}, "sample", (3, 4)),
    "language_model": ({"train/ce"}, "sample", (3, 11)),
    "gan": ({"train_g/adv", "train_d/adv"}, "fake", (3, 4)),
    "vocoder": ({"train/mel"}, "fake", (3, 4)),
}


@pytest.mark.parametrize("name", CASES)
def test_use_case_trains_and_exports(fit, load_config, tmp_path, name):
    metrics, output, shape = CASES[name]
    first, _ = train(fit, load_config(name), max_epochs=0)

    module, trainer = train(fit, load_config(name), max_epochs=3)

    logged = set(trainer.callback_metrics)
    assert metrics <= logged
    assert "valid/loss" in logged
    changed = [
        k for k, v in first.state_dict().items() if not v.equal(module.state_dict()[k])
    ]
    assert changed == list(module.state_dict())

    cfg = load_config(name, "data.batch_size=3")
    batch = next(iter(build_data(cfg).val_dataloader()))
    batch = {
        "prompt" if k == "tokens" and name == "language_model" else k: v
        for k, v in batch.items()
    }
    with torch.no_grad():
        expected = module(batch)[output]
    assert expected.shape == shape
    if needs_export.args[0]:
        return
    dynamic = load_config(name).get("export", {}).get("dynamic")
    export_pipeline(module, batch, tmp_path / "deploy", dynamic)
    torch.testing.assert_close(load(tmp_path / "deploy")(**batch)[output], expected)


def test_classifier_learns(fit, load_config):
    _, trainer = train(fit, load_config("classifier"), max_epochs=5)

    assert trainer.callback_metrics["valid/accuracy"] > 0.95


def test_scheduler_from_config(fit, load_config):
    _, trainer = train(fit, load_config("scheduler"))

    (config,) = trainer.lr_scheduler_configs
    assert config.interval == "step"
    assert config.scheduler.last_epoch == 8


def test_optimizers_only_train_their_own_params(fit, load_config):
    _, trainer = train(fit, load_config("gan"))

    # 8 batches for both, each optimizer has a weight and a bias
    assert trainer.global_step == 16
    assert [len(x.param_groups[0]["params"]) for x in trainer.optimizers] == [2, 2]


@pytest.mark.parametrize(("same_batch", "expected"), [(True, [8, 24]), (False, [2, 6])])
def test_repeat_runs_an_optimizer_more_often(fit, load_config, same_batch, expected):
    """On the same batch, or on different ones."""
    cfg = load_config("gan", "+optimizers.d.repeat=3", f"+same_batch={same_batch}")
    module, _ = train(fit, cfg)

    assert module.optimizer_order == ["g", "d", "d", "d"]
    steps = [
        next(iter(optimizer.state.values()))["step"].item()
        for optimizer in module.trainer.optimizers
    ]
    assert steps == expected


def test_every_optimizer_runs_on_every_batch(fit, load_config):
    module, trainer = train(fit, load_config("gan"))

    assert trainer.global_step == 16
    batch = next(iter(trainer.datamodule.val_dataloader()))
    result = module.training_step(batch, 0)
    assert set(result["loss_dict"]) == {"g/adv", "g/loss", "d/adv", "d/loss"}


def test_schedulers_count_their_own_turns(load_config):
    module = build_module(
        load_config("gan", "+optimizers.d.repeat=2", "+same_batch=false")
    )

    assert [module.count_turns(i, i % 3) for i in range(6)] == [0, 0, 1, 1, 2, 3]
    module.same_batch = True
    assert [module.count_turns(1, i) for i in range(3)] == [1, 2, 3]


def test_stage_changes_only_what_it_sets(load_config):
    module = build_module(load_config("classifier", "stage=finetune"))

    (config,) = module.configure_optimizers()
    assert config["optimizer"].defaults["lr"] == 1e-5
    assert isinstance(config["optimizer"], torch.optim.AdamW)


def test_stage_replaces_an_optimizer(tmp_path):
    log = run("classifier", tmp_path, "stage=sgd", "trainer.gradient_clip_val=0.5")
    summary = re.sub("[ │]+", " ", log)
    assert "stage sgd" in summary
    assert "optimizer SGD, lr 0.01" in summary
    assert "clipping gradient norm 0.5" in summary
    assert "is now torch.optim.SGD, without ['betas'] of torch.optim.AdamW" in log


@pytest.fixture
def compose_stage(tmp_path):
    """Composes a config with a stage like hydra does for a run, then drops arguments."""
    files = {
        "config": "defaults: [{model: small}, {callbacks: [a]}, _self_]\n"
        "optimizer: {_target_: torch.optim.AdamW, lr: 1, betas: [0, 0]}",
        "model/small": "net: {_target_: Small, size: 1}",
        "model/large": "net: {_target_: Large, size: 2, depth: 2}",
        "callbacks/a": "a: 1",
        "callbacks/b": "b: 1",
    }

    def compose(stage, *overrides):
        for name, text in (files | {"stage/s": stage}).items():
            path = tmp_path / f"{name}.yaml"
            path.parent.mkdir(exist_ok=True)
            path.write_text(text)
        with hydra.initialize_config_dir(str(tmp_path), version_base="1.3"):
            cfg = hydra.compose(
                "config",
                adapt_overrides(["stage=s", *overrides]),
                return_hydra_config=True,
            )
            HydraConfig.instance().set_config(cfg)
            drop_replaced_arguments(cfg)
        return cfg

    yield compose
    HydraConfig.instance().cfg = None


SWITCH_MODEL = """
defaults: [{override /model: large}, _self_]
optimizer: {_target_: torch.optim.SGD}
"""


@pytest.mark.parametrize("overrides", [(), ("model=large",)])
def test_stage_switches_a_config_group(compose_stage, overrides):
    cfg = compose_stage(SWITCH_MODEL, *overrides)

    assert cfg.model.net == {"_target_": "Large", "size": 2, "depth": 2}
    assert cfg.optimizer == {"_target_": "torch.optim.SGD"}


def test_group_with_settings_for_the_top_level(compose_stage, tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "full.yaml").write_text(
        "# @package _global_\nmodel: {_target_: large}\npipeline: [b]"
    )
    stage = "defaults: [{override /model: full}, _self_]\n"

    cfg = compose_stage(stage + "trainer: {max_epochs: 1}")

    assert cfg.model == {"_target_": "large"}
    assert cfg.pipeline == ["b"]


def test_stage_changes_an_object_of_the_group_it_switches_to(compose_stage):
    cfg = compose_stage(SWITCH_MODEL + "model: {net: {_target_: Other, size: 2}}")

    assert cfg.model.net == {"_target_": "Other", "size": 2}


def test_stage_switches_a_list_of_configs(compose_stage, messages):
    cfg = compose_stage(
        "defaults: [{override /callbacks: [b]}, _self_]\n"
        "optimizer: {_target_: torch.optim.SGD}"
    )

    assert cfg.callbacks == {"b": 1}
    assert "betas" in cfg.optimizer
    assert "arguments of objects that stage s replaces are kept" in messages[0]


BASE = {
    "optimizer": {"_target_": "a", "_partial_": True, "lr": 1, "betas": [1], "eps": 2}
}


@pytest.mark.parametrize(
    ("stage", "overrides", "expected"),
    [
        # restated arguments are kept, also with the same value
        ({"_target_": "b", "lr": 1}, (), {"lr": 1}),
        ({"_target_": "b"}, ("optimizer.eps",), {"eps": 2}),
        ({"_target_": "a", "lr": 1}, (), {"lr": 1, "betas": [1], "eps": 2}),
        ({"lr": 1}, (), {"lr": 1, "betas": [1], "eps": 2}),
    ],
)
def test_drop_arguments(stage, overrides, expected):
    stage = {"optimizer": stage}
    config: Any = OmegaConf.merge(BASE, stage)
    OmegaConf.set_struct(config, True)

    drop_arguments(config, BASE, stage, overrides)

    target = stage["optimizer"].get("_target_", "a")
    assert config.optimizer == {"_target_": target, "_partial_": True} | expected


PLATEAU = (
    "+scheduler={_target_:torch.optim.lr_scheduler.ReduceLROnPlateau,_partial_:true,"
    "patience:0,threshold:1000,threshold_mode:abs,factor:0.1}"
)


@pytest.mark.parametrize(
    ("monitor", "options", "steps"),
    [
        (None, {}, 2),
        # follows each validation, not each epoch
        (None, {"val_check_interval": 0.5}, 4),
        (None, {"check_val_every_n_epoch": 2}, 1),
        ("train/loss", {}, 2),
        ("train/loss", {"limit_val_batches": 0}, 2),
    ],
)
def test_plateau_scheduler_from_config(fit, load_config, monitor, options, steps):
    overrides = [PLATEAU] + ([f"+scheduler_monitor={monitor}"] if monitor else [])
    options = {"num_sanity_val_steps": 1, "max_epochs": 2} | options
    cfg = load_config("classifier", *overrides)
    _, trainer = train(fit, cfg, **options)

    (config,) = trainer.lr_scheduler_configs
    assert config.scheduler.last_epoch == steps
    # the first value is always the best so far
    lr = cfg.optimizer.lr * 0.1 ** (steps - 1)
    assert trainer.optimizers[0].param_groups[0]["lr"] == pytest.approx(lr)


@pytest.mark.parametrize(
    ("monitor", "hint"),
    # the second one was its name in older versions
    [("valid/los", "valid/loss"), ("train_main/loss", "train/loss")],
)
def test_plateau_scheduler_with_unknown_monitor(fit, load_config, monitor, hint):
    cfg = load_config("classifier", PLATEAU, f"+scheduler_monitor={monitor}")
    message = f"{monitor}, which is not one of .* Did you mean `{hint}`"
    with pytest.raises(ValueError, match=message):
        train(fit, cfg)


def test_null_removes_an_optimizer_and_a_loss(load_config):
    module = build_module(
        load_config("vocoder", "stage=adversarial", "optimizers.g.loss.adv=null")
    )
    assert module.optimizer_order == ["g", "d"]
    assert [x.call.name for x in module.losses["g"].losses] == ["loss_g mel"]

    module = build_module(
        load_config("vocoder", "stage=adversarial", "optimizers.d=null")
    )
    assert module.optimizer_order == ["g"]


def test_partial_is_not_needed(load_config):
    cfg = load_config("gan")
    assert "_partial_" not in OmegaConf.to_yaml(cfg)

    created = build_module(cfg).configure_optimizers()

    assert [x["optimizer"].defaults["lr"] for x in created] == [0.05, 0.05]
    assert "_partial_" not in OmegaConf.to_yaml(cfg)  # the config is not changed


def run(name, path, *overrides):
    # the installed script, which does not look for files in the current folder by itself
    script = Path(sys.executable).parent / "lightning_trainer"
    result = subprocess.run(
        [script, "--config-name", name, f"hydra.run.dir={path}", *overrides],
        check=False,
        cwd=find_project(name),
        env=project_env(),
        timeout=120,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stderr + result.stdout


def test_two_stages_from_the_command_line(tmp_path):
    """The path has a = in it, and the config has no last_ckpt or resume."""
    log = run("vocoder", tmp_path / "first")
    assert f"checkpoint: {tmp_path}/first/last.ckpt" in log
    assert (tmp_path / "first" / "metrics.csv").exists()
    (tmp_path / "first").rename(tmp_path / "stage=1")

    log = run(
        "vocoder",
        tmp_path / "second",
        "stage=adversarial",
        f"last_ckpt={tmp_path}/stage=1/last.ckpt",
    )

    assert "loaded 2 of 4 weights" in log
    assert "discriminator.linear.weight" in log
    metrics = (tmp_path / "second" / "metrics.csv").read_text().splitlines()[0]
    assert {"train_g/mel", "train_g/adv", "train_d/adv"} <= set(metrics.split(","))


@pytest.mark.parametrize(
    ("argument", "expected"),
    [
        ("last_ckpt=a/epoch=2.ckpt", "++last_ckpt=a/epoch\\=2.ckpt"),
        ("last_ckpt='a=b.ckpt'", "++last_ckpt='a=b.ckpt'"),
        ("trainer.max_epochs=3", "++trainer.max_epochs=3"),
        ("export.dir=deploy", "++export.dir=deploy"),
        ("compile=true", "++compile=true"),
        ("export.checkpoints=[a=1.ckpt,b]", "++export.checkpoints=[a\\=1.ckpt,b]"),
        ("export.checkpoints=a=*.ckpt", "++export.checkpoints=a\\=*.ckpt"),
        # these can be config groups
        ("trainer=gpu", "trainer=gpu"),
        ("stage=finetune", "+stage@_global_=finetune"),
        ("model.lr=1", "model.lr=1"),
    ],
)
def test_adapt_override(argument, expected):
    assert adapt_override(argument) == expected


def test_no_stage():
    assert adapt_overrides(["stage=null", "stage=", "a=1"]) == ["a=1"]


def test_everything_missing_is_listed_at_once(load_config):
    with pytest.raises(ValueError, match="no `model`.* and no `data`"):
        check_config(load_config("classifier", "~model", "~data"))


def make_module(**overrides) -> Any:
    layer = torch.nn.Linear(4, 4)
    config: dict[str, Any] = {
        "model": {"a": layer, "b": torch.nn.Linear(4, 4)},
        "pipeline": [
            {"module": "a", "inputs": {"input": "x"}, "output": "y"},
            {"module": "b", "inputs": {"input": "y"}, "output": "z"},
        ],
        "loss": {"l": lambda z: z.mean()},
    }
    return BaseLightningModule(**(config | overrides))


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"loss": None}, "`loss` is missing"),
        ({"pipeline": None}, "`pipeline` is missing"),
        ({"output": "y"}, "belong to the nodes of `pipeline`"),
        ({"pipeline": [{"module": "c"}]}, r"c in a pipeline is not one of"),
        ({"pipeline": [{"output": "y"}]}, "needs `module` or `fn`"),
        ({"model": {"a": 1}}, r"\['a'\] in `model` have to be modules"),
        ({"model": {"trainer": torch.nn.Identity()}}, "a in a pipeline"),
        ({"metrics": {"l": lambda z: z.mean()}}, "both a loss and a metric"),
        (
            {"metrics": {"m": {"fn": lambda z: z.mean(), "output": "l"}}},
            "both a loss and a metric",
        ),
        (
            {
                "loss": {"l": {"fn": lambda z: z.mean(), "output": "m"}},
                "metrics": {"m": lambda z: z.mean()},
            },
            "both a loss and a metric",
        ),
        ({"metrics": {"loss": lambda z: z.mean()}}, "rename that metric"),
        (
            {"metrics": {"m": {"fn": lambda z: z.mean(), "scale": 2}}},
            r"\['scale'\] of metric m are only for losses",
        ),
        ({"optimizers": {"g": {}}}, "cannot be combined with `optimizers`"),
        ({"loss": {"l": torch.nn.MSELoss}}, "is not a function"),
        ({"loss": {"l": {"inputs": {"z": "y"}}}}, "loss l needs `fn`"),
        (
            {"loss": {"l": {"fn": lambda z: z, "scales": 2}}},
            "loss l has no option `scales`, did you mean `scale`",
        ),
        (
            {"metrics": {"m": {"fn": lambda z: z, "input": {}}}},
            "metric m has no option `input`, did you mean `inputs`",
        ),
        (
            {"pipeline": [{"module": "a", "training_only": True}]},
            "node a has no option `training_only`, did you mean `train_only`",
        ),
        ({"scheduler_interval": "steps"}, "is `step` or `epoch`, not `steps`"),
        (
            {
                "pipeline": None,
                "loss": None,
                "optimizers": {
                    name: {
                        "pipeline": [{"module": "a"}],
                        "loss": {"l": lambda z: z},
                        "params": params,
                    }
                    for name, params in (("g", ["a"]), ("d", ["typo"]))
                },
            },
            r"\['typo'\] in params of d",
        ),
    ],
)
def test_mistakes_are_explained(overrides, error):
    with pytest.raises(ValueError, match=error):
        make_module(**overrides)


def test_module_name_used_by_lightning_is_rejected():
    with pytest.raises(ValueError, match="trainer is used by lightning"):
        make_module(
            model={"trainer": torch.nn.Identity()},
            pipeline=[{"module": "trainer", "output": "z"}],
        )


def test_untrained_module_is_reported(caplog):
    messages = []
    handler = logger.add(messages.append, format="{message}")
    item = {"pipeline": [{"module": "a"}], "loss": {"l": lambda z: z}, "params": ["a"]}

    make_module(pipeline=None, loss=None, optimizers={"g": item})
    logger.remove(handler)

    assert messages == ["b is not trained, it is not in params of any optimizer.\n"]


def test_missing_optimizer_is_explained():
    with pytest.raises(ValueError, match=r"no optimizer is set for \['main'\]"):
        make_module().configure_optimizers()


def test_default_checkpoint_has_a_fixed_name(tmp_path):
    assert (
        ModelCheckpoint(tmp_path, "last")
        .format_checkpoint_name({})
        .endswith("last.ckpt")
    )


def test_checkpoint_of_the_first_config_form_loads(tmp_path):
    weights = {"g.weight": torch.rand(1, 4), "g.bias": torch.rand(1)}
    checkpoint = {"state_dict": weights, "pytorch-lightning_version": "2.1.3"}
    torch.save(checkpoint, tmp_path / "last.ckpt")
    cfg = OmegaConf.create(
        {
            "last_ckpt": str(tmp_path / "last.ckpt"),
            "model": {
                "g": {
                    "_target_": "torch.nn.Linear",
                    "in_features": 4,
                    "out_features": 1,
                }
            },
            "pipeline": [{"module": "g", "inputs": {"input": "x"}, "output": "y"}],
            "loss": {"l": {"fn": "torch.mean", "inputs": {"input": "y"}}},
        }
    )

    module: Any = load_pretrained_module(cfg, strict=True)

    assert torch.equal(module.g.weight, weights["g.weight"])


class CustomModule(BaseLightningModule):
    def __init__(self, extra, **kwargs):
        super().__init__(**kwargs)
        self.extra = extra


def test_subclass_with_config_at_the_top_level(load_config):
    cfg = load_config(
        "classifier",
        "+lightning_module._target_=test_config_form.CustomModule",
        "+lightning_module.extra=3",
    )
    check_config(cfg)

    module: Any = build_module(cfg)

    assert isinstance(module, CustomModule)
    assert module.extra == 3
    assert module.optimizer_order == ["main"]


@pytest.mark.parametrize("fn", ["my_project.scale", torch.relu])
def test_function_next_to_a_module_is_rejected(fn):
    with pytest.raises(ValueError, match="fn of a has to be the name of a method"):
        make_module(pipeline=[{"module": "a", "fn": fn, "output": "z"}])


class HookOptimizerModule(BaseLightningModule):
    """Updates weights during backward, as GaLore does to save memory."""

    def configure_optimizers(self) -> Any:
        self.updates = 0

        def update(p):
            self.updates += 1
            p.grad = None

        for p in self.parameters():
            p.register_post_accumulate_grad_hook(update)


def test_optimizer_in_backward_hooks(fit):
    module: Any = HookOptimizerModule(
        torch.nn.Linear(4, 1),
        inputs={"input": "x"},
        output="y",
        loss={"l": lambda y: y.mean()},
    )

    fit(module)

    assert module.updates == 40


def test_inference_in_validation_gets_one_sample():
    batch = {"x": torch.zeros(3, 2), "text": ["a", "b"], "n": 5, "in": {"ids": [1, 2]}}

    sample = first_sample(batch)

    assert sample["x"].shape == (1, 2)
    assert (sample["text"], sample["n"], sample["in"]) == (["a"], 5, {"ids": [1]})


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
    assert "train/mse" in trainer.callback_metrics
    assert "valid/mse" in trainer.callback_metrics
    assert module({"x": torch.zeros(3, 4)})["y"].shape == (3, 1)


def test_loss_scale_and_inputs():
    module = make_simple_module(
        loss={"mse": {"fn": mean_square, "inputs": {"y": "x"}, "scale": 3}}
    )

    assert module.losses["main"](x=torch.full((2,), 2.0)) == {"mse": 12}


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


@pytest.mark.parametrize(
    "overrides",
    [
        {"loss": None},
        {"loss": {"loss": mean_square}},
        {"model": {"modules": {}, "pipelines": {}}},
    ],
)
def test_ambiguous_config_is_rejected(overrides):
    with pytest.raises(ValueError):
        make_simple_module(**overrides)


@needs_save_on_exception
def test_interrupted_training_saves_a_checkpoint(tmp_path):
    result = subprocess.run(
        [
            *(
                sys.executable,
                "-m",
                "lightningtools.cli",
                "--config-name",
                "classifier",
            ),
            *(f"hydra.run.dir={tmp_path}", "trainer.accelerator=cpu"),
            "+trainer.callbacks=[{_target_: toy.Interrupt, step: 3}]",
        ],
        check=False,
        cwd=find_project("classifier"),
        env=project_env(),
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1, result.stderr[-3000:]
    checkpoint = torch.load(tmp_path / "last.ckpt", weights_only=False)
    assert checkpoint["global_step"] == 3


def test_export_uses_averaged_weights(fit, load_config, tmp_path):
    callbacks = pytest.importorskip("lightning.pytorch.callbacks")
    if not hasattr(callbacks, "EMAWeightAveraging"):
        pytest.skip("needs lightning 2.6")
    cfg = load_config("flow_matching", f"+last_ckpt={tmp_path}/last.ckpt")
    average = callbacks.EMAWeightAveraging(decay=0.9)
    checkpoint = ModelCheckpoint(tmp_path, "last")

    train(fit, cfg, callbacks=[average, checkpoint], enable_checkpointing=True)

    saved = torch.load(tmp_path / "last.ckpt", weights_only=False)
    module: Any = load_pretrained_module(cfg, strict=True)
    for name, value in module.state_dict().items():
        torch.testing.assert_close(value, saved["state_dict"][name])
        assert not torch.allclose(value, saved["current_model_state"][name])

    batch = next(iter(build_data(cfg).val_dataloader()))
    export_pipeline(module, batch, tmp_path / "export")
    regular: Any = build_module(cfg)
    regular.load_state_dict(saved["current_model_state"])
    exported = load(tmp_path / "export")(**batch)["sample"]
    torch.testing.assert_close(exported, module(batch)["sample"])
    assert not torch.allclose(exported, regular(batch)["sample"])


@pytest.mark.parametrize("form", [bool, list, dict])
def test_compile_only_in_training(fit, load_config, tmp_path, form):
    torch.compiler.reset()  # it stops compiling the same code after a few tests
    calls = []

    def backend(graph, inputs):
        calls.append(graph)
        return graph.forward

    names: Any = {
        bool: True,
        list: ["generator"],
        dict: {"generator": {"backend": backend}},
    }[form]
    cfg = load_config("gan")
    module: Any = build_module(cfg)
    module.compile_options = module.find_compiled(names)
    if form is not dict:  # the default backend is slow to compile
        for options in module.compile_options.values():
            options["backend"] = backend
    weights = list(module.state_dict())
    batch = next(iter(build_data(cfg).val_dataloader()))
    module(batch)
    assert not calls

    fit(module, datamodule=build_data(cfg))

    assert calls
    assert list(module.compile_options) == (
        ["generator", "discriminator"] if form is bool else ["generator"]
    )
    assert list(module.state_dict()) == weights


def test_compile_of_unknown_module_is_rejected(load_config):
    with pytest.raises(ValueError, match="generater"):
        build_module(load_config("gan", "+compile=[generater]"))


@needs_export
def test_train_only_node_is_left_out_elsewhere(fit, load_config, tmp_path):
    seen: set[tuple[bool, bool]] = set()
    cfg = load_config("chain")
    cfg.pipeline = [{"fn": "toy.shift", "train_only": True}, *cfg.pipeline]
    module: Any = build_module(cfg)
    handle = module.encoder.linear.register_forward_pre_hook(
        lambda layer, args: seen.add(
            (torch.is_grad_enabled(), bool((args[0] > 50).any()))
        )
    )

    # the summary also runs it, to count FLOPs
    options = {"max_epochs": 1, "enable_model_summary": False}
    fit(module, datamodule=build_data(cfg), **options)
    with torch.no_grad():
        module.forward({"image": torch.zeros(2, 4)})
    handle.remove()
    export_pipeline(module, {"image": torch.zeros(2, 4)}, tmp_path / "out")

    # shifted in training, but not in validation and inference
    assert seen == {(True, True), (False, False)}
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert [node["name"] for node in manifest["nodes"]] == ["encoder", "decoder"]


def test_train_only_node_with_a_new_name(load_config):
    cfg = load_config("chain")
    node = {"fn": "toy.shift", "train_only": True, "output": "shifted"}
    cfg.pipeline[0].inputs.x = "shifted"
    cfg.pipeline = [node, *cfg.pipeline]

    with pytest.raises(
        MissingInputError, match="shift only runs in training, so its output"
    ):
        build_module(cfg).forward({"image": torch.zeros(2, 4)})


def test_batch_that_is_not_a_dict(fit, load_config):
    cfg = load_config("classifier", "+data.transform=toy.as_tuples")

    with pytest.raises(TypeError, match=r"has to be a dict .* not a tuple.*names: "):
        train(fit, cfg)


def test_export_without_the_stage_of_the_checkpoint(load_config, tmp_path):
    trained = build_module(load_config("vocoder", "stage=adversarial"))
    path = tmp_path / "last.ckpt"
    torch.save(
        {
            "state_dict": trained.state_dict(),
            "global_step": 1,
            "pytorch-lightning_version": "2.6.0",
        },
        path,
    )
    cfg = load_config("vocoder", f"+last_ckpt={path}")

    with pytest.raises(RuntimeError, match="Unexpected key") as error:
        load_module(cfg, OmegaConf.create())
    assert "including stage=..." in "".join(traceback.format_exception(error.value))


def test_inference_is_needed_with_several_optimizers(load_config):
    module = build_module(load_config("gan", "~inference"))

    with pytest.raises(ValueError, match="set `inference` .* a list of nodes"):
        module.forward({"noise": torch.zeros(2, 4)})


def test_resuming_with_max_epochs_as_the_number_of_new_ones(tmp_path):
    run("classifier", tmp_path / "first", "trainer.max_epochs=2")
    resume = [f"last_ckpt={tmp_path}/first/last.ckpt", "resume=true"]
    runs = {
        "more": ["trainer.max_epochs=3"],
        "same": ["trainer.max_epochs=2"],
    }

    with ThreadPoolExecutor() as pool:
        started = {
            k: pool.submit(run, "classifier", tmp_path / k, *resume, *v)
            for k, v in runs.items()
        }
    logs = {k: v.result() for k, v in started.items()}

    assert "nothing was trained" not in logs["more"]
    assert "nothing was trained, the checkpoint already has 2 epochs" in logs["same"]
    # lightning says this about our own callbacks otherwise
    assert "will override existing callbacks" not in logs["more"]
    with pytest.raises(AssertionError, match="max_epochs is the total"):
        run("classifier", tmp_path / "less", *resume, "trainer.max_epochs=0")


def test_stage_in_defaults_and_on_the_command_line(tmp_path):
    with pytest.raises(AssertionError, match="Remove it from `defaults`"):
        run("staged", tmp_path, "stage=sgd")


@pytest.mark.parametrize(
    ("override", "suggestion"),
    [
        ("+metric={accuracy: models.accuracy}", "metrics"),
        ("+print_result=true", "print_results"),
    ],
)
def test_misspelled_setting_is_rejected(load_config, override, suggestion):
    cfg = load_config("classifier", "~metrics", override)

    with pytest.raises(ValueError, match=f"did you mean `{suggestion}`"):
        check_names(cfg)


def test_own_settings_are_accepted(load_config):
    cfg = load_config("classifier", "+project_name=a", "+losses={}", "+lr=1")

    check_names(cfg)


WARMUP = (
    "+scheduler={_target_: torch.optim.lr_scheduler.LambdaLR, lr_lambda: "
    "{_target_: toy.warmup, _partial_: true%s}}"
)


@pytest.mark.parametrize(("extra", "steps"), [("", 2), (", steps: 4", 4)])
def test_function_of_a_scheduler_can_be_saved(fit, load_config, tmp_path, extra, steps):
    cfg = load_config("classifier", WARMUP % extra, "+scheduler_interval=step")
    _, trainer = train(fit, cfg, max_epochs=0)

    trainer.save_checkpoint(tmp_path / "last.ckpt")

    (rate,) = trainer.lr_scheduler_configs[0].scheduler.get_last_lr()
    assert rate == pytest.approx(cfg.optimizer.lr / steps)


def test_name_of_a_function_as_text(load_config):
    cfg = load_config("classifier", "+scheduler_interval=step")
    scheduler = {
        "_target_": "torch.optim.lr_scheduler.LambdaLR",
        "lr_lambda": "toy.warmup",
    }
    OmegaConf.update(cfg, "scheduler", scheduler, force_add=True)

    with pytest.raises(Exception, match="'str' object is not callable") as error:
        build_module(cfg).configure_optimizers()
    assert "_partial_: true" in "".join(traceback.format_exception(error.value))


def test_scheduler_interval_has_to_be_chosen(load_config):
    module = build_module(load_config("scheduler", "~scheduler_interval"))

    with pytest.raises(ValueError, match="set scheduler_interval .* of main"):
        module.configure_optimizers()


@pytest.mark.parametrize("target", [(), ("+trainer._target_=lightning.Trainer",)])
def test_clipping_can_be_set_in_the_trainer(load_config, tmp_path, target):
    clipping = "trainer.gradient_clip_val=0.5"
    cfg = load_config(
        "classifier", clipping, f"trainer.default_root_dir={tmp_path}", *target
    )

    if target:  # needs an output folder of hydra otherwise
        assert build_trainer(cfg).gradient_clip_val is None
    assert build_module(cfg).gradient_clip_val == 0.5

    with pytest.raises(ValueError, match="can only be `norm`"):
        build_trainer(
            load_config("classifier", "trainer.gradient_clip_algorithm=value")
        )


def test_resuming_needs_a_checkpoint(load_config):
    with pytest.raises(ValueError, match="no `last_ckpt`, the checkpoint to `resume`"):
        check_config(load_config("classifier", "resume=true"))
    check_config(load_config("classifier", "resume=true", "last_ckpt=last.ckpt"))


def test_former_name_of_resume(load_config):
    with pytest.raises(ValueError, match="now called `resume`"):
        check_names(load_config("classifier", "+load_optimizer=true"))


def test_optimizers_can_have_any_name(fit):
    def node(name):
        return {"module": name, "inputs": {"input": "x"}, "output": "y"}

    names = ["val", "inference"]
    module = BaseLightningModule(
        {name: torch.nn.Linear(4, 1) for name in names},
        inference=[node("val")],
        optimizers={
            name: {
                "params": [name],
                "pipeline": [node(name)],
                "loss": {"l": {"fn": torch.square, "inputs": {"input": "y"}}},
                "optimizer": partial(torch.optim.SGD, lr=0.01),
            }
            for name in names
        },
    )

    trainer = fit(module, val=True)

    assert {"train_val/l", "train_inference/l", "valid/l"} <= set(
        trainer.callback_metrics
    )


@pytest.mark.parametrize("name", ["step", "skipped"])
def test_reserved_names_are_rejected(name):
    module: Any = make_simple_module(output=name)
    with pytest.raises(ValueError, match=f"'{name}'.* returned by model are reserved"):
        module.compute_loss("main", {"x": torch.ones(2, 4)})
    with pytest.raises(ValueError, match=f"'{name}'.* in the batch are reserved"):
        module.compute_loss("main", {"x": torch.ones(2, 4), name: 1})


@pytest.mark.parametrize("repeat", [0, -1, 1.5])
def test_wrong_repeat_is_rejected(load_config, repeat):
    with pytest.raises(ValueError, match=f"repeat of optimizer d .*not `{repeat}`"):
        build_module(load_config("gan", f"+optimizers.d.repeat={repeat}"))


def test_train_only_loss_is_left_out_of_validation(fit, load_config):
    cfg = load_config("vocoder", "stage=adversarial")
    _, trainer = train(fit, cfg, max_epochs=1)

    metrics = trainer.callback_metrics
    assert {"train_g/adv", "train_g/mel"} <= set(metrics)
    assert "valid/adv" not in metrics
    assert metrics["valid/loss"] == metrics["valid/mel"]


def test_loss_can_have_another_weight_in_validation(fit):
    mse = {"fn": mean_square, "output": "mse"}
    module = make_simple_module(
        loss={
            "mse": {**mse, "scale": 10, "train_only": True},
            "mse_val": {**mse, "scale": 2, "val_only": True},
        }
    )
    batch = {"x": torch.ones(2, 4)}
    expected = mean_square(module.model(batch["x"]))
    for optimizer_idx, scale in ((0, 10), (None, 2)):
        _, losses, _ = module.compute_loss("main", batch, optimizer_idx)
        assert losses == {"mse": scale * expected, "loss": scale * expected}

    metrics = fit(module, val=True).callback_metrics
    assert {"train/mse", "valid/mse"} <= set(metrics)
    assert not [name for name in metrics if "mse_val" in name]
    assert metrics["valid/loss"] == metrics["valid/mse"]


def test_val_only_loss_does_not_train():
    module = make_simple_module(
        loss={
            "mse": mean_square,
            "other": {"fn": mean_square, "val_only": True},
        }
    )
    _, losses, _ = module.compute_loss("main", {"x": torch.ones(2, 4)}, 0)
    assert set(losses) == {"mse", "loss"}
    _, losses, _ = module.compute_loss("main", {"x": torch.ones(2, 4)})
    assert set(losses) == {"mse", "other", "loss"}


def test_wrong_val_only_is_rejected(load_config):
    only_val = {"fn": mean_square, "val_only": True}
    with pytest.raises(ValueError, match="every loss of main has `val_only: true`"):
        make_simple_module(loss={"mse": only_val})
    with pytest.raises(ValueError, match="loss mse .*both `train_only` and `val_only`"):
        make_simple_module(loss={"mse": {**only_val, "train_only": True}})
    with pytest.raises(ValueError, match="'val_only'.* of metric a are only for"):
        make_simple_module(metrics={"a": only_val})
    cfg = load_config("gan", "+optimizers.d.loss.extra={fn: toy.shift, val_only: true}")
    with pytest.raises(
        ValueError, match=r"\['extra'\] of d .*only g is used in validation"
    ):
        build_module(cfg)


def test_validation_needs_a_loss():
    with pytest.raises(ValueError, match="every loss has `train_only: true`"):
        make_simple_module(loss={"mse": {"fn": mean_square, "train_only": True}})


def test_train_only_is_not_for_metrics():
    with pytest.raises(ValueError, match="'train_only'.* of metric a are only for"):
        make_simple_module(metrics={"a": {"fn": mean_square, "train_only": True}})
