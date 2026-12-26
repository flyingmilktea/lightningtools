from typing import Any

import lightning as L
import numpy as np
import pytest
import torch
from conftest import ToyDataset, ToyModule

from lightningtools.callbacks import SwitchDataLoaderScheduler
from lightningtools.data import DataModule, make_loader


class FakeRayDataset:
    def __init__(self, name, log):
        self.name = name
        self.log = log

    def iter_torch_batches(self, **kwargs):
        self.log.append(self.name)
        return torch.utils.data.DataLoader(ToyDataset(), **kwargs)


def test_switch_dataset_between_epochs(fit):
    log = []
    datamodule = DataModule(
        train_dataloader={"batch_size": 2},
        val_dataloader={"batch_size": 2},
        train_dataset=[FakeRayDataset("first", log), FakeRayDataset("second", log)],
        val_dataset=FakeRayDataset("val", []),
    )

    fit(
        ToyModule(),
        datamodule=datamodule,
        callbacks=[SwitchDataLoaderScheduler([1, 2])],
        max_epochs=4,
        reload_dataloaders_every_n_epochs=1,
    )

    # stays on the last dataset after the last stage ends
    assert log == ["first", "second", "second", "second"]


def test_single_train_dataset():
    log = []
    dataset = FakeRayDataset("only", log)

    DataModule({}, {}, dataset, dataset).train_dataloader()

    assert log == ["only"]


@pytest.fixture
def digits() -> Any:
    """100 images of 8x8, each filled with its index."""
    datasets = pytest.importorskip("datasets", reason="needs the examples group")
    return datasets.Dataset.from_dict(
        {
            "image": [np.full((8, 8), i, dtype=np.uint8) for i in range(100)],
            "label": list(range(100)),
        },
        features=datasets.Features(
            {"image": datasets.Image(), "label": datasets.Value("int64")}
        ),
    )


def scale(batch):
    return batch | {"image": batch["image"].float() / 255}


def labels(loader):
    return [i for batch in loader for i in batch["label"].tolist()]


@pytest.mark.parametrize("streaming", [False, True])
def test_huggingface_images(digits, streaming):
    if streaming:
        digits = digits.to_iterable_dataset(num_shards=2)
    datamodule = DataModule(train=digits, val=digits, transform=scale, batch_size=5)

    batch = next(iter(datamodule.train_dataloader()))
    assert batch["image"].shape == (5, 1, 8, 8)
    assert batch["image"].dtype == torch.float32
    torch.testing.assert_close(batch["image"][:, 0, 0, 0] * 255, batch["label"].float())

    first, second = (labels(datamodule.train_dataloader()) for _ in range(2))
    assert sorted(first) == sorted(second) == list(range(100))
    assert first != list(range(100))
    assert labels(datamodule.val_dataloader()) == list(range(100))


@pytest.mark.parametrize("num_workers", [0, 2])
def test_streaming_changes_order_every_epoch(digits, num_workers):
    loader = make_loader(
        digits.to_iterable_dataset(num_shards=2),
        train=True,
        batch_size=5,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        transform=scale,
    )

    epochs = [labels(loader) for _ in range(3)]

    assert len({tuple(epoch) for epoch in epochs}) == 3


class RecordLabels(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.epochs: list[list[int]] = []

    def on_train_epoch_start(self):
        self.epochs.append([])

    def training_step(self, batch, batch_idx):
        self.epochs[-1] += batch["label"].tolist()
        return self.weight.sum()

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def test_streaming_order_continues_on_resume(fit, digits, tmp_path):
    def make_datamodule():
        return DataModule(train=digits.to_iterable_dataset(), batch_size=10)

    L.seed_everything(1)
    full = RecordLabels()
    fit(full, datamodule=make_datamodule(), max_epochs=2)
    first = RecordLabels()
    trainer = fit(first, datamodule=make_datamodule(), max_epochs=1)
    trainer.save_checkpoint(tmp_path / "last.ckpt")
    resumed = RecordLabels()
    fit(
        resumed,
        datamodule=make_datamodule(),
        max_epochs=2,
        ckpt_path=tmp_path / "last.ckpt",
    )

    assert full.epochs[0] != full.epochs[1]
    assert first.epochs + resumed.epochs == full.epochs


def test_streaming_ranks_get_different_samples(digits):
    ranks = [
        labels(
            make_loader(
                digits.to_iterable_dataset(num_shards=2),
                train=True,
                rank=rank,
                world_size=2,
                batch_size=5,
            )
        )
        for rank in range(2)
    ]

    assert sorted(ranks[0] + ranks[1]) == list(range(100))


def test_format_set_by_the_user_is_kept(digits):
    def to_float(rows):
        return {"x": [np.asarray(image, dtype=np.float32) for image in rows["image"]]}

    loader = make_loader(digits.with_transform(to_float), batch_size=4)

    assert next(iter(loader))["x"].shape == (4, 8, 8)


def pad(samples):
    return torch.nn.utils.rnn.pad_sequence(
        [sample["x"] for sample in samples], batch_first=True
    )


def test_samples_of_different_lengths(digits):
    dataset = type(digits).from_dict({"x": [[1], [1, 2, 3]]})

    assert next(iter(make_loader(dataset, batch_size=2, collate_fn=pad))).tolist() == [
        [1, 0, 0],
        [1, 2, 3],
    ]


def test_dataset_without_split_is_rejected(digits):
    import datasets

    with pytest.raises(ValueError, match=r"pick one split .*\['train'\]"):
        make_loader(datasets.DatasetDict({"train": digits}))


def test_pytorch_dataset_and_loader(fit):
    loader = torch.utils.data.DataLoader(ToyDataset(), batch_size=2)
    datamodule = DataModule(train=ToyDataset(), val=loader, batch_size=4)

    trainer = fit(ToyModule(), datamodule=datamodule)

    assert trainer.global_step == 10
    assert "valid/loss" in trainer.callback_metrics
    assert datamodule.val_dataloader() is loader


def test_transform_works_with_ray_datasets():
    loader = make_loader(
        FakeRayDataset("ray", []), transform=lambda batch: batch["x"] + 1, batch_size=2
    )

    assert [len(list(loader)) for _ in range(2)] == [20, 20]
    assert next(iter(loader))[0, 0] == 1


@pytest.mark.parametrize("arguments", [{}, {"train": [1], "train_dataset": [1]}])
def test_training_data_is_set_once(arguments):
    with pytest.raises(ValueError, match="either train or train_dataset"):
        DataModule(**arguments)
