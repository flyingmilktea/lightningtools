"""Hooks that lightning itself only calls with automatic optimization."""

from collections import Counter
from typing import Any

import lightning as L
import pytest
import torch
from conftest import ToyDataset, ToyModule
from lightning.pytorch.callbacks import Callback

HOOKS = (
    "on_before_zero_grad",
    "optimizer_zero_grad",
    "on_before_backward",
    "backward",
    "on_after_backward",
    "optimizer_step",
    "on_before_optimizer_step",
    "configure_gradient_clipping",
    "lr_scheduler_step",
)
OF_CALLBACKS = [name for name in HOOKS if hasattr(Callback, name)]


def record(cls, calls, names=HOOKS):
    """A subclass that writes down which hooks are called."""

    def wrap(name):
        def hook(self, *args, **kwargs):
            calls.append(name)
            return getattr(super(recorded, self), name)(*args, **kwargs)

        return hook

    recorded: Any = type(cls.__name__, (cls,), {name: wrap(name) for name in names})
    return recorded


class Plain(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(4, 1)

    def training_step(self, batch, batch_idx):
        return self.layer(batch["x"]).square().mean()

    def configure_optimizers(self) -> Any:
        optimizer = torch.optim.SGD(self.parameters(), 0.1)
        return [optimizer], [every_step(optimizer)]


def every_step(optimizer):
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, 0.5)
    return {"scheduler": scheduler, "interval": "step"}


def loader_of(batch_size, count=40):
    data = torch.utils.data.Subset(ToyDataset(), range(count))
    return torch.utils.data.DataLoader(data, batch_size=batch_size)


@pytest.mark.parametrize("batches", [1, 2])
def test_same_hooks_as_automatic_optimization(fit, batches):
    def hooks_of(module_cls, *args, setup=lambda module: None, **settings):
        of_module: list[str] = []
        of_callback: list[str] = []
        module = record(module_cls, of_module)(*args)
        setup(module)
        callback = record(Callback, of_callback, OF_CALLBACKS)()
        fit(module, loader=loader_of(2, 8), callbacks=[callback], **settings)
        return of_module, of_callback

    def setup(module):
        module.accumulate_grad_batches = batches
        module.configure_schedulers = lambda optimizers: [every_step(optimizers[0])]

    ours, ours_callback = hooks_of(ToyModule, setup=setup)
    theirs, theirs_callback = hooks_of(Plain, accumulate_grad_batches=batches)

    assert ours_callback == theirs_callback
    # lightning also calls optimizer_step around the forward and backward
    without_step = [[n for n in x if n != "optimizer_step"] for x in (ours, theirs)]
    assert without_step[0] == without_step[1]
    assert Counter(ours)["optimizer_step"] == Counter(theirs)["optimizer_step"]
    assert set(ours) == set(HOOKS)


class AccumulatesInHooks(ToyModule):
    """Accumulation for a single optimizer, as a project could write it."""

    batches = 4

    def is_end(self, batch_idx):
        return (batch_idx + 1) % self.batches == 0 or self.trainer.is_last_batch

    def backward(self, loss, *args, **kwargs):
        super().backward(loss / self.batches, *args, **kwargs)

    def optimizer_zero_grad(self, epoch, batch_idx, optimizer):
        if batch_idx % self.batches == 0:
            super().optimizer_zero_grad(epoch, batch_idx, optimizer)

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        if self.is_end(batch_idx):
            super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        else:
            assert optimizer_closure is not None
            optimizer_closure()

    def lr_scheduler_step(self, scheduler, metric):
        if self.is_end(self.trainer.fit_loop.epoch_loop.batch_idx):
            super().lr_scheduler_step(scheduler, metric)


def test_hooks_can_accumulate_gradients(fit):
    def train(module):
        module.gradient_clip_val = 0.1
        module.configure_schedulers = lambda optimizers: [every_step(optimizers[0])]
        torch.manual_seed(0)
        module.load_state_dict({k: torch.ones_like(v) for k, v in start.items()})
        trainer = fit(module, loader=loader_of(2, 28), max_epochs=2)  # 14 batches
        return trainer, module.state_dict()

    built_in = ToyModule()
    start = built_in.state_dict()
    built_in.accumulate_grad_batches = 4
    expected_trainer, expected = train(built_in)
    trainer, weights = train(AccumulatesInHooks())

    assert trainer.global_step == expected_trainer.global_step == 8
    lr = [t.optimizers[0].param_groups[0]["lr"] for t in (trainer, expected_trainer)]
    assert lr[0] == lr[1]
    for name, weight in expected.items():
        assert not torch.equal(weight, torch.ones_like(weight))
        assert torch.allclose(weights[name], weight, atol=1e-7), name


def test_own_clipping(fit):
    class Module(ToyModule):
        def configure_gradient_clipping(self, optimizer, *args, **kwargs):
            for group in optimizer.param_groups:
                for param in group["params"]:
                    param.grad.zero_()

    module = Module()
    before = {k: v.clone() for k, v in module.state_dict().items()}
    fit(module)
    assert all(torch.equal(v, before[k]) for k, v in module.state_dict().items())


def test_unused_closure_is_an_error(fit):
    class Module(ToyModule):
        def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
            optimizer.step()

    with pytest.raises(RuntimeError, match="did not use its optimizer_closure"):
        fit(Module())
