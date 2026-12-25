import torch
from conftest import ToyDataset, ToyModule

from lightningtools.data import DataModule
from lightningtools.scheduler import SwitchDataLoaderScheduler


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
