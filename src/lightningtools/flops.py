"""Lets lightning count the FLOPs of each module in the table printed before training."""

from typing import Any

from lightning.pytorch.callbacks import Callback, ModelSummary
from lightning.pytorch.utilities.model_summary import ModelSummary as SummaryTable
from lightning.pytorch.utilities.seed import isolate_rng
from loguru import logger
from torch.utils.data import DataLoader, IterableDataset

from lightningtools import reporter
from lightningtools.data.skipping import SkippingCollate


def first_sample_of(loader: Any) -> Any:
    """A batch of one sample, without starting workers or advancing the loader. None if the
    dataset has no index, since reading a stream could take long.
    """
    if (
        not isinstance(loader, DataLoader)
        or isinstance(loader.dataset, IterableDataset)
        or not hasattr(loader.dataset, "__getitem__")
    ):
        return None
    sample = loader.dataset[0]
    # without a batch size, the dataset returns batches
    is_batch = loader.batch_sampler is None
    batch = loader.collate_fn(sample if is_batch else [sample])
    if isinstance(loader.collate_fn, SkippingCollate):
        batch, _ = batch  # None if the sample failed to load
    return batch


class CountFlops(Callback):
    """Runs the pipelines of training on one sample while lightning makes the table.

    Lightning would run forward, which is inference: that leaves out modules that are only
    used in training, and can be a long loop with a sampler. BaseLightningModule adds this
    callback itself.
    """

    def __init__(self):
        super().__init__()
        self.is_active = False

    def setup(self, trainer: Any, pl_module: Any, stage: str) -> None:
        if (
            stage != "fit"
            or pl_module.example_input_array is not None  # set by a subclass
            or not hasattr(SummaryTable, "total_flops")  # older versions of lightning
            or not any(isinstance(x, ModelSummary) for x in trainer.callbacks)
            # weights can be split among processes
            or trainer.world_size > 1
        ):
            return
        source = trainer.fit_loop._data_source
        if hasattr(
            getattr(source.instance, "train_dataset", None), "iter_torch_batches"
        ):
            return  # ray would already start to read the dataset
        try:
            with isolate_rng():
                batch = first_sample_of(source.dataloader())
        except Exception as error:  # noqa: BLE001, training will raise it if it matters
            logger.warning(f"FLOPs are not counted, no sample was loaded: {error}")
            return
        if batch is None:
            return

        def run_training_pipelines(batch):
            try:
                with isolate_rng(), reporter.pause():
                    for name in dict.fromkeys(pl_module.optimizer_order):
                        pl_module.pipelines[name](
                            **batch,
                            step=pl_module.count_batches(),
                            optimizer_idx=pl_module.optimizer_order.index(name),
                        )
            except Exception as error:  # noqa: BLE001, must not stop training
                logger.warning(f"FLOPs are incomplete: {error}")

        self.is_active = True
        pl_module.example_input_array = (batch,)
        # only on this object, and only until the table is made
        pl_module.forward = run_training_pipelines

    def on_fit_start(self, trainer: Any, pl_module: Any) -> None:
        # callbacks of the module come after the table, which is one of the trainer
        if self.is_active:
            self.is_active = False
            pl_module.example_input_array = None
            del pl_module.forward
