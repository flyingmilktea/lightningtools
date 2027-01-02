import logging
from types import SimpleNamespace
from typing import Any

import lightning as L
import pytest
import torch
from conftest import ToyDataset, ToyModule
from lightning.pytorch.callbacks import Callback, ModelSummary, RichModelSummary
from loguru import logger

from lightningtools.cli import quiet_libraries
from lightningtools.data import DataModule
from lightningtools.progress import ConsoleResults


@pytest.fixture
def messages():
    seen = []
    handler = logger.add(lambda message: seen.append(message.record["message"]))
    yield seen
    logger.remove(handler)


def test_validation_results_are_printed_every_epoch(fit, messages):
    module = ToyModule()
    module.print_results = True
    fit(module, val=True, max_epochs=2, num_sanity_val_steps=1)

    results = [x for x in messages if x.startswith("epoch")]
    assert len(results) == 2
    assert results[0].startswith("epoch 0, step 19: valid/")
    assert "valid/loss" in results[1]


def test_training_results_are_printed_without_validation(fit, messages):
    module = ToyModule()
    module.print_results = True
    fit(module, max_epochs=2)

    results = [x for x in messages if x.startswith("epoch")]
    assert len(results) == 2
    assert "train_g/loss" in results[0]


def test_results_are_not_printed_by_default(fit, messages):
    fit(ToyModule(), val=True)

    assert not [x for x in messages if x.startswith("epoch")]


@pytest.mark.parametrize(
    ("names", "same_batch", "shown"),
    [
        (("g",), True, {"loss"}),
        (("g", "d"), True, {"loss"}),
        (("g", "d"), False, {"loss_g", "loss_d"}),
    ],
)
def test_progress_bar_shows_total_loss(fit, names, same_batch, shown):
    module = ToyModule(names)
    module.same_batch = same_batch
    trainer = fit(module, enable_progress_bar=True)

    bar = trainer.progress_bar_callback
    metrics = bar.get_metrics(trainer, trainer.lightning_module)
    assert shown <= set(metrics)
    assert all(isinstance(metrics[name], float) for name in shown)


def test_loss_is_not_read_on_every_step(fit, monkeypatch):
    """Each read makes the GPU finish its work first."""
    reads = []
    item = torch.Tensor.item
    monkeypatch.setattr(torch.Tensor, "item", lambda x: reads.append(x) or item(x))
    monkeypatch.setattr(ConsoleResults, "refresh_every", 1000)

    fit(ToyModule(), enable_progress_bar=True, log_every_n_steps=1000)

    assert len(reads) < 10


def test_web_requests_are_hidden_unless_verbose(monkeypatch):
    request_logger = logging.getLogger("httpx")
    monkeypatch.setattr(request_logger, "level", logging.NOTSET)
    monkeypatch.setattr(logging.getLogger("huggingface_hub"), "propagate", True)
    monkeypatch.setattr(logging.getLogger(), "level", logging.DEBUG)
    quiet_libraries()
    assert request_logger.level == logging.NOTSET

    monkeypatch.setattr(logging.getLogger(), "level", logging.INFO)
    quiet_libraries()
    assert request_logger.level == logging.WARNING


def test_ads_of_lightning_are_hidden(monkeypatch, caplog):
    messages = logging.getLogger("lightning.pytorch.utilities.rank_zero")
    monkeypatch.setattr(messages, "filters", [])
    quiet_libraries()

    with caplog.at_level(logging.INFO, messages.name):
        messages.info("💡 Tip: For seamless cloud logging, try installing [litlogger]")
        messages.info("GPU available: True")

    assert [x.getMessage() for x in caplog.records] == ["GPU available: True"]


def test_unshuffled_ray_data_gives_a_warning(messages):
    dataset = SimpleNamespace(iter_torch_batches=lambda **options: iter(()))

    DataModule(train=dataset, local_shuffle_buffer_size=None)
    assert not messages

    DataModule(train=dataset, batch_size=2)
    assert "not shuffled" in messages[0]


@pytest.mark.parametrize("names", [("g",), ("g", "d")])
def test_progress_bar_ends_with_the_last_loss(fit, names):
    """Also if the epoch is shorter than the time between updates."""
    module = ToyModule(names)
    losses = {}

    class Record(Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            losses[pl_module.name_of_loss(batch_idx)] = outputs["loss"].item()

    trainer = fit(module, enable_progress_bar=True, callbacks=[Record()])

    bar: Any = trainer.progress_bar_callback
    shown = bar.get_metrics(trainer, module)
    assert {name: shown[name] for name in losses} == losses


@pytest.mark.parametrize(
    ("options", "depths"),
    [
        ({}, [1]),
        ({"callbacks": [RichModelSummary(max_depth=2)]}, [2]),
        ({"enable_model_summary": False}, []),
    ],
)
def test_model_summary_of_the_user_is_kept(tmp_path, options, depths):
    trainer: Any = L.Trainer(
        accelerator="cpu",
        max_epochs=1,
        logger=False,
        default_root_dir=tmp_path,
        **options,
    )
    trainer.fit(ToyModule(), torch.utils.data.DataLoader(ToyDataset()))

    found = [x._max_depth for x in trainer.callbacks if isinstance(x, ModelSummary)]
    assert found == depths
