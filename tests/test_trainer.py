import math
from functools import partial
from typing import Any

import pytest
import torch
from conftest import ToyDataset, ToyModule
from lightning.pytorch.plugins.precision import MixedPrecision, Precision
from loguru import logger
from omegaconf import OmegaConf

from lightningtools import reporter
from lightningtools.cli import register_resolvers
from lightningtools.config import OptimizerConfig
from lightningtools.loading import build_module
from lightningtools.optimizing import gradient_norm
from lightningtools.summary import describe_run
from lightningtools.trainer import BaseLightningModule


@pytest.mark.parametrize(
    ("names", "same_batch", "steps"),
    [(("g",), True, 20), (("g", "d"), True, 40), (("g", "d"), False, 20)],
)
def test_fit_updates_every_optimizer(fit, names, same_batch, steps):
    module = ToyModule(names)
    module.same_batch = same_batch
    before = {k: v.clone() for k, v in module.state_dict().items()}

    trainer = fit(module, val=True)

    assert trainer.global_step == steps
    for name, weight in module.state_dict().items():
        assert not torch.equal(before[name], weight), name
    for name in names:
        section = "train" if len(names) == 1 else f"train_{name}"
        assert f"{section}/loss" in trainer.callback_metrics
    assert "valid/loss" in trainer.callback_metrics


def test_gradients_are_freed_between_steps(fit):
    class Check(ToyModule):
        def on_train_batch_end(self, *args, **kwargs):
            assert all(p.grad is None for p in self.parameters())

    assert fit(Check()).global_step == 20


def test_resume_from_checkpoint(fit, tmp_path):
    trainer = fit(ToyModule())
    trainer.save_checkpoint(tmp_path / "last.ckpt")

    resumed = fit(ToyModule(), ckpt_path=tmp_path / "last.ckpt", max_epochs=2)

    assert resumed.global_step == 40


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


def test_failed_inference_can_stop_training(fit):
    def failing_log_eval(*args):
        raise RuntimeError("inference failed")

    module: Any = ToyModule()
    module.log_eval = failing_log_eval
    module.raise_eval_errors = True

    with pytest.raises(RuntimeError, match="inference failed"):
        fit(module, val=True)


def test_log_eval_receives_inference_pipeline_output(fit):
    outputs = []
    module: Any = ToyModule()
    module.log_eval = lambda batch, output, inference: outputs.append(inference)

    fit(module, val=True)

    assert len(outputs) == 1
    assert outputs[0]["y_g"].shape == (1, 1)


def test_get_method_resolver_is_registered():
    register_resolvers()
    cfg = OmegaConf.create(
        {"fn": "${get_method:math.sqrt}"}, flags={"allow_objects": True}
    )

    assert cfg.fn is math.sqrt


class SingleOptimizerModule(ToyModule):
    configure_optimizers = BaseLightningModule.configure_optimizers


def test_single_optimizer_from_argument(fit):
    module: Any = SingleOptimizerModule()
    module.optimizer_configs = {"g": OptimizerConfig(partial(torch.optim.SGD, lr=0.5))}

    trainer = fit(module)

    assert trainer.optimizers[0].param_groups[0]["lr"] == 0.5


def test_loss_named_like_the_total_gives_a_warning(fit):

    module: Any = ToyModule()
    module.losses["g"] = lambda **kwargs: {
        "loss": kwargs["y_g"] ** 2,
        "other": kwargs["y_g"].abs(),
    }
    messages = []
    handler = logger.add(lambda message: messages.append(message.record["message"]))
    fit(module)
    logger.remove(handler)

    assert len([x for x in messages if "the total replaces `loss`" in x]) == 1


@pytest.mark.parametrize("scale", [None, 2.0**8])
def test_gradients_are_clipped_without_loss_scale(fit, scale):
    """As with precision=16-mixed, which needs a GPU."""
    if scale is None:
        plugin = Precision()
    elif not hasattr(torch.amp, "GradScaler"):
        pytest.skip("only scales losses on GPUs before torch 2.3")
    else:
        scaler = torch.amp.GradScaler("cpu", init_scale=scale)
        plugin = MixedPrecision("16-mixed", "cpu", scaler)
    module: Any = ToyModule(lr=1.0)
    torch.nn.init.constant_(module.g.weight, 100.0)
    module.gradient_clip_val = 0.5
    before = [p.detach().clone() for p in module.parameters()]

    trainer = fit(module, plugins=[plugin], limit_train_batches=1)

    # the gradient is 2 * y * x, and y is 0 in this batch for the first sample
    assert 0.5 < trainer.callback_metrics["train/grad_norm"] < 100
    moved = [(a - b.detach()).flatten() for a, b in zip(before, module.parameters())]
    assert torch.cat(moved).norm() == pytest.approx(0.5, rel=1e-3)


def test_inference_only_runs_for_log_eval(fit):
    class Module(ToyModule):
        calls = 0

        def forward(self, batch):
            self.calls += 1
            return super().forward(batch)

    class LoggingModule(Module):
        def log_eval(self, batch, model_output, inference_output):
            sizes.append([len(batch["x"]), len(inference_output["y_g"])])

    sizes = []
    module, logging_module = Module(), LoggingModule()
    # counting FLOPs replaces forward
    fit(module, val=True, enable_model_summary=False)
    fit(logging_module, val=True, enable_model_summary=False)

    assert (module.calls, logging_module.calls) == (0, 1)
    assert sizes == [[2, 1]]


def test_gradients_are_clipped_when_the_hook_is_overridden(fit):
    class Module(ToyModule):
        def on_before_optimizer_step(self, optimizer):
            grads = [p.grad.flatten() for p in optimizer.param_groups[0]["params"]]
            norms.append(torch.cat(grads).norm().item())

    norms: list[float] = []
    module: Any = Module(lr=1.0)
    torch.nn.init.constant_(module.g.weight, 100.0)
    module.gradient_clip_val = 0.5
    before = [p.detach().clone() for p in module.parameters()]

    fit(module, limit_train_batches=1)

    moved = [(a - b.detach()).flatten() for a, b in zip(before, module.parameters())]
    assert torch.cat(moved).norm() == pytest.approx(0.5, rel=1e-3)
    assert norms[0] > 0.5  # the hook sees them before clipping


def test_hook_set_on_the_object_is_kept(fit):
    calls = []
    module: Any = ToyModule()
    module.gradient_clip_val = 0.5
    module.on_before_optimizer_step = calls.append

    trainer = fit(module, limit_train_batches=4)

    assert len(calls) == trainer.global_step == 4


@pytest.mark.parametrize("same_batch", [False, True])
def test_pipeline_waits_for_its_first_loss(fit, same_batch):
    """Like a discriminator that starts later."""
    module: Any = ToyModule(("g", "d"))
    module.same_batch = same_batch
    module.losses["d"].losses[0].start_step = 10
    steps: dict[str, list[int]] = {"g": [], "d": []}
    for name in ("g", "d"):
        pipeline = module.pipelines[name]

        def run(pipeline=pipeline, name=name, **values):
            steps[name].append(values["step"])
            result = pipeline(**values)
            module.pipelines[name].skipped = pipeline.skipped
            return result

        run.skipped = []  # ty: ignore
        module.pipelines[name] = run
    start = module.d.weight.detach().clone()

    fit(module, val=True)

    trained = [step for step in steps["d"] if step]
    assert trained
    assert min(trained) >= 10
    assert min(steps["g"]) == 0
    assert not torch.equal(module.d.weight, start)


def logged(trainer, name):
    return [
        float(values[name]) for _, values in trainer.logger.metrics if name in values
    ]


@pytest.mark.parametrize("limit", [None, 0.01])
@pytest.mark.parametrize("batches", [1, 4])
def test_gradient_norm_is_logged_before_clipping(fit, limit, batches):
    class Module(ToyModule):
        def on_before_optimizer_step(self, optimizer):
            grads = [p.grad.flatten() for p in optimizer.param_groups[0]["params"]]
            norms.append(torch.cat(grads).norm().item())

    norms: list[float] = []
    module = Module()
    module.gradient_clip_val = limit
    module.accumulate_grad_batches = batches

    trainer = fit(module, log_every_n_steps=batches)

    found = logged(trainer, "train/grad_norm")
    assert len(norms) == 20 // batches
    assert found == pytest.approx(norms, rel=1e-4)
    assert max(found) > 0.01


def test_optimizers_with_their_own_limit(fit):
    """Each weight moves by at most the limit, since lr is 1."""
    module: Any = ToyModule(("a", "b", "c"), lr=1.0)
    module.same_batch = True
    module.gradient_clip_val = 0.5
    module.optimizer_configs["b"].gradient_clip_val = 0.25
    module.optimizer_configs["c"].gradient_clip_val = 0
    for name in "abc":
        torch.nn.init.constant_(getattr(module, name).weight, 100.0)
    before = {k: v.clone() for k, v in module.state_dict().items()}

    trainer = fit(module, limit_train_batches=1)

    moved = {}
    for name in "abc":
        parts = [
            (v - before[k]).flatten()
            for k, v in module.state_dict().items()
            if k.startswith(name)
        ]
        moved[name] = torch.cat(parts).norm().item()
    assert moved["a"] == pytest.approx(0.5, rel=1e-3)
    assert moved["b"] == pytest.approx(0.25, rel=1e-3)
    assert moved["c"] == pytest.approx(
        trainer.callback_metrics["train_c/grad_norm"].item(), rel=1e-3
    )
    rows = dict(describe_run(module, trainer))
    assert rows["clipping"] == [
        "a: gradient norm 0.5",
        "b: gradient norm 0.25",
        "c: none",
    ]


def test_gradient_norm_of_sparse_gradients():
    dense, sparse = (torch.nn.Parameter(torch.zeros(4, 2)) for _ in range(2))
    dense.grad = torch.tensor([[3.0, 0], [0, 0], [0, 0], [0, 0]])
    sparse.grad = torch.sparse_coo_tensor(
        torch.tensor([[1, 1]]), torch.tensor([[2.0, 0], [2.0, 0]]), (4, 2)
    )
    assert gradient_norm([dense, sparse]).item() == 5


@pytest.mark.parametrize("value", [-1, "high"])
def test_wrong_limit_of_an_optimizer(load_config, value):
    cfg = load_config("gan", f"+optimizers.d.gradient_clip_val={value}")
    with pytest.raises(
        ValueError, match=f"gradient_clip_val of optimizer d .* `{value}`"
    ):
        build_module(cfg)


def test_limit_of_an_optimizer_in_the_config(load_config):
    limits = ["trainer.gradient_clip_val=2", "+optimizers.d.gradient_clip_val=1"]
    module = build_module(load_config("gan", *limits))
    assert [module.clip_val_of(name) for name in ("g", "d")] == [2, 1]


def test_gradient_norm_is_logged_between_steps(fit):
    """The logger writes at batches 3, 6, 9 and so on, and the optimizer steps at 4 and 8."""
    module = ToyModule()
    module.accumulate_grad_batches = 4
    trainer = fit(module, log_every_n_steps=3)
    assert len(logged(trainer, "train/grad_norm")) >= 4


def module_that_records_steps(same_batch=False, batches=1):
    """Also reports the step, to compare it with the one in the logs."""
    module: Any = ToyModule(("g", "d"))
    module.same_batch = same_batch
    module.accumulate_grad_batches = batches
    seen: dict[str, list[int]] = {"g": [], "d": []}

    def make_loss(name):
        def loss(step, **values):
            if module.training:
                seen[name].append(step)
            reporter.report(f"step_{name}", float(step))
            return {"l": values[f"y_{name}"] ** 2}

        return loss

    for name in seen:
        module.losses[name] = make_loss(name)
    return module, seen


@pytest.mark.parametrize("batches", [1, 4])
@pytest.mark.parametrize("same_batch", [False, True])
def test_steps_are_batches(fit, tmp_path, same_batch, batches):
    module, seen = module_that_records_steps(same_batch, batches)
    trainer = fit(module, val=True, max_epochs=2, val_check_interval=10)
    trainer.save_checkpoint(tmp_path / "last.ckpt")

    steps = list(range(40))
    expected = (
        {"g": steps, "d": steps} if same_batch else {"g": steps[::2], "d": steps[1::2]}
    )
    assert seen == expected

    # same as the step that lightning gives to loggers
    for name in ("step_g", "step_d", "valid/step_g"):
        found = [(x, v[name]) for x, v in trainer.logger.metrics if name in v]
        assert found
        # the last one of each optimizer when they take turns
        assert all(0 <= step - value < 2 for step, value in found), name
        if same_batch:
            assert all(step == value for step, value in found), name
    # one batch for each optimizer if they take turns
    media = [step for step, name in trainer.logger.media if name == "direct_d"]
    assert media == ([0, 10, 20, 30] if same_batch else [1, 11, 21, 31])

    resumed, seen = module_that_records_steps(same_batch, batches)
    fit(resumed, max_epochs=3, ckpt_path=tmp_path / "last.ckpt")
    assert min(seen["g"]) == 40
    assert max(seen["d"]) == 59
