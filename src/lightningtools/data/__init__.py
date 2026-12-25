"""Dataset for reconstruction scheme."""

import lightning as L
from loguru import logger
from omegaconf import ListConfig


class DataModule(L.LightningDataModule):
    """train_dataset can be a list with one dataset for each training phase, see
    SwitchDataLoaderScheduler. Switching phase only takes effect with
    reload_dataloaders_every_n_epochs=1 in the trainer.
    """

    def __init__(
        self, train_dataloader, val_dataloader, train_dataset, val_dataset, safe=False
    ):
        super().__init__()
        if isinstance(train_dataset, (list, tuple, ListConfig)):
            self.train_datasets = list(train_dataset)
        else:
            self.train_datasets = [train_dataset]
        self.train_dataset = self.train_datasets[0]
        self.val_dataset = val_dataset
        self.train_dataloader_internal = train_dataloader
        self.val_dataloader_internal = val_dataloader

    def set_phase(self, stageindex):
        if stageindex >= len(self.train_datasets):
            logger.warning(f"no dataset for phase {stageindex}, keeping current one")
            return
        self.train_dataset = self.train_datasets[stageindex]

    def train_dataloader(self):
        return self.train_dataset.iter_torch_batches(**self.train_dataloader_internal)

    def val_dataloader(self):
        return self.val_dataset.iter_torch_batches(**self.val_dataloader_internal)
