from typing import Any

import lightning as L
import numpy as np
import pytest
import torch
from conftest import ToyDataset, ToyModule
from loguru import logger
from omegaconf import OmegaConf
from torch.utils.data import default_collate, default_convert

from lightningtools.callbacks import SwitchDataLoaderScheduler
from lightningtools.cli import check_config
from lightningtools.data import DataModule, SkipSample, make_loader
from lightningtools.flops import first_sample_of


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
        train=[FakeRayDataset("first", log), FakeRayDataset("second", log)],
        val=FakeRayDataset("val", []),
    )

    fit(
        ToyModule(),
        datamodule=datamodule,
        callbacks=[SwitchDataLoaderScheduler([1, 2])],
        max_epochs=4,
        reload_dataloaders_every_n_epochs=1,
    )

    # stays on the last dataset after the last phase ends
    assert log == ["first", "second", "second", "second"]


def test_single_train_dataset():
    log = []
    dataset = FakeRayDataset("only", log)

    DataModule(dataset, dataset).train_dataloader()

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


class BrokenDataset(ToyDataset):
    """Each sample is its index, and those in broken raise an error."""

    def __init__(self, broken, size=20):
        self.broken = set(broken)
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        if index in self.broken:
            raise OSError(f"cannot read file {index}")
        return {"x": torch.full((4,), float(index)), "label": index}


@pytest.fixture
def warnings():
    messages: list[str] = []
    handler = logger.add(
        lambda m: messages.append(m.record["message"]), level="WARNING"
    )
    yield messages
    logger.remove(handler)


@pytest.mark.parametrize("num_workers", [0, 2])
def test_samples_that_fail_are_skipped_by_default(warnings, num_workers):
    loader = make_loader(
        BrokenDataset([3, 7]), batch_size=5, num_workers=num_workers, transform=scale_x
    )

    for _ in range(2):  # they are only reported once
        assert labels(loader) == [i for i in range(20) if i not in (3, 7)]

    assert warnings == [
        f"skipped sample {i}, OSError: cannot read file {i}" for i in (3, 7)
    ]


def scale_x(batch):
    return batch | {"x": batch["x"] / 10}


def test_too_many_failures_are_an_error():
    loader = make_loader(BrokenDataset([1, 2, 3]), batch_size=2, skip_errors=2)

    with pytest.raises(RuntimeError, match=r"(?s)more than 2 samples.*read file 3"):
        list(loader)


def test_dataset_where_everything_fails_is_an_error():
    loader = make_loader(BrokenDataset(range(20)), batch_size=2)

    with pytest.raises(RuntimeError, match=r"(?s)every sample failed.*read file 19"):
        list(loader)


@pytest.mark.parametrize("off", [0, None, False])
def test_skipping_can_be_turned_off(off):
    with pytest.raises(OSError, match="cannot read file 3"):
        list(make_loader(BrokenDataset([3]), batch_size=2, skip_errors=off))


@pytest.mark.parametrize("batch_size", [1, None])
def test_empty_batches_are_replaced(batch_size):
    loader: Any = make_loader(
        BrokenDataset([0, 1, 5, 19]),
        batch_size=batch_size,
        collate_fn=default_collate if batch_size else default_convert,
    )

    found = [int(batch["label"]) for batch in loader]

    assert found == [2, 2, 2, 3, 4, 4, *range(6, 19), 18]
    assert len(found) == len(loader)


@pytest.mark.parametrize("options", [{}, {"overfit_batches": 20}])
def test_validates_when_the_last_batch_fails(fit, options):
    dataset = BrokenDataset([19])
    datamodule = DataModule(train=dataset, val=dataset, batch_size=1)

    trainer = fit(ToyModule(), datamodule=datamodule, max_epochs=1, **options)

    assert trainer.global_step == 20
    assert "valid/loss" in trainer.callback_metrics


def test_errors_in_collate_and_transform_are_not_skipped():
    def fail(batch):
        raise ValueError("bug in transform")

    with pytest.raises(ValueError, match="bug in transform"):
        list(make_loader(BrokenDataset([]), batch_size=2, transform=fail))


def test_huggingface_image_that_cannot_be_read(digits, warnings):
    import datasets

    rows = digits.cast_column("image", datasets.Image(decode=False)).to_list()
    rows[3]["image"] = {"bytes": b"not an image", "path": None}
    dataset = datasets.Dataset.from_list(rows, features=digits.features)

    assert labels(make_loader(dataset, batch_size=5)) == [
        i for i in range(100) if i != 3
    ]
    assert len(warnings) == 1
    assert "skipped sample 3, UnidentifiedImageError" in warnings[0]


def test_skip_errors_is_rejected_where_it_does_not_work(digits):
    ray, loader = FakeRayDataset("ray", []), torch.utils.data.DataLoader(ToyDataset())
    for dataset in (ray, loader, digits.to_iterable_dataset()):
        with pytest.raises(ValueError, match="skip_errors does not work"):
            make_loader(dataset, skip_errors=5)
        make_loader(dataset, skip_errors=0)


def test_skip_errors_can_differ_for_validation():
    dataset = BrokenDataset([3])
    datamodule = DataModule(
        train=dataset, val=dataset, batch_size=2, val_dataloader={"skip_errors": 0}
    )

    assert len(labels(datamodule.train_dataloader())) == 19
    with pytest.raises(OSError, match="cannot read file 3"):
        labels(datamodule.val_dataloader())


def test_old_data_config_is_rejected():
    config = OmegaConf.create({"model": {}, "data_module": {"data_module": {}}})

    with pytest.raises(ValueError, match="the config has no `data`"):
        check_config(config)


class Tuples(torch.utils.data.Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, index):
        return torch.ones(2) * index, index


def double(batch):
    return batch | {"image": batch["image"] * 2}


def test_names_for_tuples():
    data = DataModule(
        Tuples(), Tuples(), names=["image", "label"], transform=double, batch_size=2
    )

    batch = list(data.val_dataloader())[1]

    assert batch["image"].tolist() == [[4, 4], [6, 6]]
    assert batch["label"].tolist() == [2, 3]


@pytest.mark.parametrize(
    ("dataset", "names", "error"),
    [
        (Tuples(), ["image"], "but batches have 2 values"),
        (ToyDataset(), ["image"], r"already have the names \['x'\]"),
    ],
)
def test_names_that_do_not_fit(dataset, names, error):
    data = DataModule(dataset, dataset, names=names)

    with pytest.raises(ValueError, match=error):
        next(iter(data.val_dataloader()))


@pytest.mark.parametrize("kind", ["sampler", "batch_sampler"])
def test_own_sampler_decides_the_order(kind):
    order: Any = [3, 1, 2, 0]
    if kind == "batch_sampler":
        order = torch.utils.data.BatchSampler(order, 2, drop_last=False)
        options = {kind: order}
    else:
        options = {kind: order, "batch_size": 2}
    data = DataModule(ToyDataset(), train_dataloader=options)

    loader: Any = data.train_dataloader()
    batches = [(batch["x"][:, 0] * 40).round().tolist() for batch in loader]
    assert batches == [[3, 1], [2, 0]]
    assert first_sample_of(loader)["x"].shape == (1, 4)


class PickyDataset(BrokenDataset):
    """Also leaves out every fourth sample on purpose."""

    def __getitem__(self, index):
        if index % 4 == 3:
            raise SkipSample("too short" if index < 200 else "too long")
        return super().__getitem__(index)


@pytest.mark.parametrize("num_workers", [0, 2])
@pytest.mark.parametrize("skip_errors", [0, 100])
def test_samples_skipped_on_purpose(messages, num_workers, skip_errors):
    """More than the limit of skip_errors, which they do not count towards."""
    dataset = PickyDataset([], size=500)
    loader = make_loader(
        dataset, batch_size=5, num_workers=num_workers, skip_errors=skip_errors
    )

    for _ in range(2):
        assert labels(loader) == [i for i in range(500) if i % 4 != 3]

    assert [str(m).strip() for m in messages] == [
        "skipped 125 of 500 samples: too long (75), too short (50)"
    ]


def test_real_errors_still_count():
    with pytest.raises(OSError, match="cannot read file 4"):
        list(make_loader(PickyDataset([4]), batch_size=2, skip_errors=0))
    with pytest.raises(RuntimeError, match="more than 1 samples failed"):
        list(make_loader(PickyDataset([4, 5]), batch_size=2, skip_errors=1))


def test_reasons_are_logged_for_a_part_of_an_epoch(fit, messages):
    datamodule = DataModule(PickyDataset([]), batch_size=4, shuffle=False)
    fit(ToyModule(), datamodule=datamodule, limit_train_batches=2)
    found = [str(m) for m in messages if "too short" in str(m)]
    assert len(found) == 1


@pytest.mark.parametrize("batch_size", [1, 4])
def test_every_sample_skipped_is_an_error(batch_size):
    subset: Any = torch.utils.data.Subset(PickyDataset([]), [3, 7, 11])
    with pytest.raises(
        RuntimeError, match=r"every sample was skipped: too short \(3\)"
    ):
        list(make_loader(subset, batch_size=batch_size))


def test_skip_sample_where_it_does_not_work(digits):
    def skip(batch):
        raise SkipSample("too short")

    with pytest.raises(
        SkipSample, match=r"too short\. .* not in collate_fn or transform"
    ):
        list(make_loader(PickyDataset([]), batch_size=2, transform=skip))
    streaming = digits.to_iterable_dataset().map(skip)
    with pytest.raises(SkipSample, match=r"too short\. .* nor for streaming"):
        list(make_loader(streaming, batch_size=2))
