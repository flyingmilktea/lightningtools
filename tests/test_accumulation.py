"""Gradients of several batches before each step of an optimizer."""

from typing import Any

import pytest
import torch
from conftest import ToyDataset, ToyModule

from lightningtools.cli import build_trainer
from lightningtools.loading import build_module
from lightningtools.summary import describe_run


class Recorder(ToyModule):
    """Keeps the gradients that each optimizer step uses."""

    def __init__(self, *args, accumulate=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.accumulate_grad_batches = accumulate
        self.steps: list[Any] = []

    def on_before_optimizer_step(self, optimizer):
        name = next(
            name
            for name in self.names
            if getattr(self, name).weight is optimizer.param_groups[0]["params"][0]
        )
        batches = self.trainer.fit_loop.epoch_loop.batch_idx + 1
        self.steps.append((name, batches, getattr(self, name).weight.grad.clone()))


def loader_of(batch_size, count=40):
    data = torch.utils.data.Subset(ToyDataset(), range(count))
    return torch.utils.data.DataLoader(data, batch_size=batch_size)


def test_same_as_a_larger_batch(fit):
    small, large = Recorder(accumulate=4), Recorder()
    large.load_state_dict(small.state_dict())

    assert fit(small, loader=loader_of(2)).global_step == 5
    assert fit(large, loader=loader_of(8)).global_step == 5

    for name, weight in large.state_dict().items():
        assert torch.allclose(weight, small.state_dict()[name], atol=1e-7), name


def test_epoch_ends_with_a_step(fit):
    module = Recorder(accumulate=4)

    trainer = fit(module, loader=loader_of(2, 12), max_epochs=2)  # 6 batches

    assert [batches for _, batches, _ in module.steps] == [4, 6, 4, 6]
    assert trainer.global_step == 4
    assert all(p.grad is None for p in module.parameters())


def test_optimizers_accumulate_their_own_turns(fit):
    module = Recorder(("g", "d"), accumulate=2)
    module.same_batch = False

    fit(module, loader=loader_of(2, 14))  # 7 batches, g has 4 turns and d has 3

    steps = [(name, batches) for name, batches, _ in module.steps]
    assert steps == [("g", 3), ("d", 4), ("g", 7), ("d", 7)]


@pytest.mark.parametrize("same_batch", [False, True])
def test_gradients_of_other_optimizers_are_left_out(fit, same_batch):
    """The loss of g goes through d, which must not change the step of d."""

    class Chained(Recorder):
        def __init__(self, leak):
            torch.manual_seed(0)
            super().__init__(("g", "d"), accumulate=2, lr=0.0)
            self.same_batch = same_batch
            module: Any = self
            module.losses["g"] = lambda **values: {
                "l_g": values["y_g"] ** 2 + leak * module.d(values["x"]) ** 2
            }

    clean, leaking = Chained(0), Chained(1)
    fit(clean)
    fit(leaking)

    def of_d(module):
        return torch.stack([grad for name, _, grad in module.steps if name == "d"])

    assert torch.allclose(of_d(clean), of_d(leaking))


def test_scheduler_counts_steps(fit):
    def configure(optimizers):
        scheduler = torch.optim.lr_scheduler.StepLR(optimizers[0], 1, 0.5)
        return [{"scheduler": scheduler, "interval": "step", "frequency": 2}]

    module = Recorder(accumulate=4, lr=1.0, configure_schedulers=configure)
    trainer = fit(module, loader=loader_of(2))  # 5 steps

    assert trainer.optimizers[0].param_groups[0]["lr"] == 0.25


def test_batch_without_gradient_does_not_delay_the_step(fit):
    class Sometimes(Recorder):
        def compute_loss(self, name, batch, optimizer_idx=None):
            if self.trainer.fit_loop.epoch_loop.batch_idx % 2:
                return None
            return super().compute_loss(name, batch, optimizer_idx)

    module = Sometimes(accumulate=2)
    fit(module, loader=loader_of(2, 8))

    assert [batches for _, batches, _ in module.steps] == [2, 4]


def test_setting_in_the_trainer(load_config, tmp_path):
    accumulate = "trainer.accumulate_grad_batches=4"
    cfg = load_config("classifier", accumulate)
    module = build_module(cfg)
    assert module.accumulate_grad_batches == 4

    target = [
        f"trainer.default_root_dir={tmp_path}",
        "+trainer._target_=lightning.Trainer",
    ]
    trainer = build_trainer(load_config("classifier", accumulate, *target))
    assert trainer.accumulate_grad_batches == 1  # lightning would refuse it

    with pytest.raises(ValueError, match="number of batches from 1, not `0`"):
        build_module(load_config("classifier", "trainer.accumulate_grad_batches=0"))


def test_shown_before_training(fit):
    module = Recorder(accumulate=4)
    rows = dict(describe_run(module, fit(module)))
    assert rows["accumulation"] == ["4 batches for each step"]


def test_loss_scale_of_several_optimizers_is_rejected(fit, monkeypatch):
    module = Recorder(("g", "d"), accumulate=2)
    monkeypatch.setattr(
        "lightning.pytorch.Trainer.precision", property(lambda self: "16-mixed")
    )
    with pytest.raises(ValueError, match="Use bf16-mixed"):
        fit(module)


def test_repeats_on_the_same_batch_are_rejected(load_config):
    """They would add up gradients of that batch instead of several ones."""
    overrides = ["+trainer.accumulate_grad_batches=2", "+optimizers.d.repeat=2"]
    with pytest.raises(ValueError, match="does not work with `repeat`"):
        build_module(load_config("gan", *overrides))
    build_module(load_config("gan", *overrides, "+same_batch=false"))
