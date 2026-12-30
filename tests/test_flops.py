"""FLOPs in the table that lightning prints before training."""

from typing import Any

import lightning as L
import pytest
import torch
from conftest import ToyDataset, ToyModule, needs_newer_lightning
from lightning.pytorch.callbacks import ModelSummary
from loguru import logger

from lightningtools.data import DataModule
from lightningtools.trainer import BaseLightningModule


class RecordTable(ModelSummary):
    total: Any = None
    columns: Any = None

    @staticmethod
    def summarize(summary_data, *args, total_flops=0, **kwargs):
        RecordTable.total = total_flops
        RecordTable.columns = dict(summary_data)


@pytest.fixture
def count(fit):
    RecordTable.total, RecordTable.columns = None, {}

    def _count(module, **options):
        fit(module, callbacks=[RecordTable()], **options)
        return RecordTable.total

    return _count


@needs_newer_lightning
def test_all_modules_of_training_are_counted(count):
    """Inference only has g. A linear layer with 4 inputs has 4 multiplications, which
    torch counts as 8.
    """
    module: Any = ToyModule(("g", "d"))

    assert count(module) == 16
    assert [x.strip() for x in RecordTable.columns["FLOPs"]] == ["8", "8"]
    # inference works as usual afterwards
    assert module.example_input_array is None
    assert list(module({"x": torch.ones(2, 4)})) == ["y_g"]


def make_random_module() -> Any:
    torch.manual_seed(0)
    return BaseLightningModule(
        torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout()),
        inputs={"input": "x"},
        output="y",
        loss={"l": lambda y: y.mean()},
        optimizer=lambda params: torch.optim.SGD(params, lr=0.1),
    )


def test_random_numbers_of_training_stay_the_same(fit):
    """With shuffling and dropout."""
    weights = []
    for enable_model_summary in (True, False):
        module = make_random_module()
        data = DataModule(ToyDataset(), batch_size=4)
        torch.manual_seed(1)
        fit(module, datamodule=data, enable_model_summary=enable_model_summary)
        weights.append(module.model[0].weight)

    assert torch.equal(*weights)


def test_sample_that_fails_to_load(count):
    """The data module skips it in training too."""

    class Broken(ToyDataset):
        def __getitem__(self, index):
            if index == 0:
                raise OSError("broken")
            return super().__getitem__(index)

    assert count(ToyModule(), datamodule=DataModule(Broken(), batch_size=4)) == 0


class Stream(torch.utils.data.IterableDataset):
    def __iter__(self):
        yield from (ToyDataset()[i] for i in range(4))


def test_streams_are_not_read(count):
    trainer: Any = L.Trainer(
        accelerator="cpu", max_epochs=1, logger=False, enable_checkpointing=False
    )
    trainer.callbacks.append(RecordTable())
    trainer.fit(ToyModule(), torch.utils.data.DataLoader(Stream()))

    assert RecordTable.total == 0
    assert trainer.global_step == 4


@needs_newer_lightning
def test_errors_do_not_stop_training(count):
    messages: list[Any] = []
    handler = logger.add(messages.append, format="{message}")

    def fails_on_one_sample(y_g):
        assert len(y_g) > 1, "only one"
        return y_g

    module = ToyModule(activation=fails_on_one_sample)
    count(module)
    logger.remove(handler)

    assert module.trainer.global_step == 20
    assert any(x.startswith("FLOPs are incomplete: only one") for x in messages)
