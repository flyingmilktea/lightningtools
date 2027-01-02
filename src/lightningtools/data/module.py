"""Data module for Hugging Face, PyTorch and Ray datasets."""

import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import partial
from typing import Any

import lightning as L
import torch
from loguru import logger
from omegaconf import ListConfig
from torch.utils.data import DataLoader, IterableDataset, default_collate

from lightningtools.data.nodes import NodeDataset, make_data_node, plain_partial
from lightningtools.data.skipping import (
    SkippingCollate,
    SkippingDataset,
    SkippingLoader,
)

SHUFFLE_BUFFER = 10000
SKIP_ERRORS = 100


class Collate:
    """Collates samples, then applies transform to the batch. Runs in the workers."""

    def __init__(
        self,
        collate_fn: Callable[[list[Any]], Any] | None = None,
        transform: Callable[[Any], Any] | None = None,
    ):
        self.collate_fn = plain_partial(collate_fn or default_collate)
        self.transform = transform

    def __call__(self, samples: list[Any]) -> Any:
        batch = self.collate_fn(samples)
        return batch if self.transform is None else self.transform(batch)


class NameValues:
    """Turns batches of tuples into a dict, then applies transform."""

    def __init__(
        self, names: str | Iterable[str], transform: Callable[[Any], Any] | None = None
    ):
        self.names = [names] if isinstance(names, str) else list(names)
        self.transform = transform
        if len(set(self.names)) != len(self.names):
            raise ValueError(f"names of data has duplicates, got {self.names}.")

    def __call__(self, batch: Any) -> Any:
        if isinstance(batch, Mapping):
            raise ValueError(  # noqa: TRY004
                f"batches already have the names {sorted(batch)}, remove `names` of data."
            )
        values = batch if isinstance(batch, (tuple, list)) else [batch]
        if len(values) != len(self.names):
            raise ValueError(
                f"names of data has {self.names}, but batches have {len(values)} values."
            )
        result = dict(zip(self.names, values))
        return result if self.transform is None else self.transform(result)


class TransformedLoader:
    """Applies transform to each batch of an iterable that cannot do so itself."""

    def __init__(self, loader: Iterable[Any], transform: Callable[[Any], Any]):
        self.loader = loader
        self.transform = transform

    def __iter__(self) -> Iterator[Any]:
        return map(self.transform, self.loader)


class StreamingLoader(DataLoader):
    """Tells the dataset which epoch it is, or it would repeat the same order.

    Lightning only does this for samplers, which streaming datasets do not have. Without
    get_epoch, every time it is iterated counts as an epoch. Lightning can do that several
    times in the same one, such as when resuming with versions before 2.5.
    """

    epoch = 0
    get_epoch: Callable[[], int] | None = None

    def __iter__(self):
        dataset: Any = self.dataset
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(
                self.epoch if self.get_epoch is None else self.get_epoch()
            )
        self.epoch += 1
        return super().__iter__()


def is_huggingface(dataset: Any, *names: str) -> bool:
    # not imported here, since it is optional. It already is if dataset is from it
    module = sys.modules.get("datasets")
    return module is not None and isinstance(
        dataset, tuple(getattr(module, name) for name in names)
    )


def has_index(dataset: Any) -> bool:
    return not (
        isinstance(dataset, (DataLoader, IterableDataset))
        or hasattr(dataset, "iter_torch_batches")
        or is_huggingface(dataset, "IterableDataset")
    )


def with_tensors(dataset: Any) -> Any:
    """Images of hugging face datasets are PIL objects otherwise, which cannot be batched."""
    if is_huggingface(dataset, "Dataset") and dataset.format["type"] is None:
        return dataset.with_format("torch")
    return dataset


def prepare(
    dataset: Any,
    nodes: Iterable[Mapping[str, Any]],
    keep: str | Iterable[str] | None = None,
    names: str | Iterable[str] | None = None,
) -> NodeDataset:
    """A dataset that runs nodes on each sample of another one, to mix datasets that have to
    be loaded in different ways. The options are those of DataModule.
    """
    if not has_index(dataset):
        raise ValueError(
            "prepare does not work with streaming datasets, ray datasets or a DataLoader, "
            f"got {type(dataset).__name__}."
        )
    calls = [make_data_node(item) for item in nodes]
    if any(train_only for _, train_only in calls):
        raise ValueError(
            "train_only does not work in `prepare`, which does not know what the dataset is "
            "for. Leave the node out of the one for `val`, or add it to `nodes` of `data`."
        )
    keep = [keep] if isinstance(keep, str) else keep
    name_values = None if names is None else NameValues(names)
    return NodeDataset(
        with_tensors(dataset), [call for call, _ in calls], keep, name_values
    )


def make_loader(
    dataset: Any,
    *,
    train: bool = False,
    transform: Callable[[Any], Any] | None = None,
    add_nodes: Callable[[Any], NodeDataset] | None = None,
    get_epoch: Callable[[], int] | None = None,
    rank: int = 0,
    world_size: int = 1,
    **options: Any,
) -> Iterable[Any]:
    """Turn any supported dataset into something that can be iterated for batches.

    options are arguments of DataLoader, or of iter_torch_batches for ray datasets.
    Streaming datasets also take shuffle_buffer, the number of samples to shuffle among.
    Datasets with an index also take skip_errors, the number of samples that may fail to
    load before it is an error. add_nodes wraps them, to run nodes on each sample.
    """
    indexed = has_index(dataset)
    skip_errors = options.pop("skip_errors", SKIP_ERRORS if indexed else 0)
    if skip_errors is True:
        skip_errors = SKIP_ERRORS
    if add_nodes is not None and not indexed:
        raise ValueError(
            "nodes and keep do not work with streaming datasets, ray datasets or a finished "
            f"DataLoader, got {type(dataset).__name__}. Use `transform`, which gets a batch."
        )
    if skip_errors and not indexed:
        raise ValueError(
            "skip_errors does not work with streaming datasets, ray datasets or a finished "
            f"DataLoader, got {type(dataset).__name__}. Use train_dataloader or "
            "val_dataloader to set it for only one of the two."
        )
    if isinstance(dataset, DataLoader):
        if transform is not None:
            raise ValueError(
                "names and transform cannot be added to a finished DataLoader."
            )
        return dataset
    if hasattr(dataset, "iter_torch_batches"):
        loader = dataset.iter_torch_batches(**options)
        return loader if transform is None else TransformedLoader(loader, transform)
    if is_huggingface(dataset, "DatasetDict", "IterableDatasetDict"):
        raise ValueError(f"pick one split of the dataset out of {list(dataset)}.")

    streaming = isinstance(dataset, IterableDataset)
    dataset = with_tensors(dataset)
    if is_huggingface(dataset, "IterableDataset"):
        streaming = True
        if dataset._formatting is None:
            dataset = dataset.with_format("torch")
        shuffle_buffer = options.pop("shuffle_buffer", SHUFFLE_BUFFER)
        if options.pop("shuffle", train):
            # same seed on every rank, so that they get different samples
            seed = torch.initial_seed() % 2**31
            dataset = dataset.shuffle(seed=seed, buffer_size=shuffle_buffer)
        if world_size > 1:
            from datasets.distributed import split_dataset_by_node

            dataset = split_dataset_by_node(dataset, rank=rank, world_size=world_size)

    if add_nodes is not None:
        dataset = add_nodes(dataset)
    options["collate_fn"] = Collate(options.get("collate_fn"), transform)
    if streaming:
        loader = StreamingLoader(dataset, **options)
        loader.get_epoch = get_epoch
        return loader
    if options.get("sampler") is None and options.get("batch_sampler") is None:
        options.setdefault("shuffle", train)
    options["collate_fn"] = SkippingCollate(options["collate_fn"])
    return SkippingLoader(SkippingDataset(dataset, skip_errors or 0), **options)


def is_rows(dataset: Any) -> bool:
    """Whether a list is one dataset, instead of one for each training phase."""
    return len(dataset) > 0 and isinstance(dataset[0], Mapping)


class DataModule(L.LightningDataModule):
    """
    train and val are Hugging Face datasets (also streaming), PyTorch datasets, lists of
    dicts, ray datasets or a finished DataLoader. Training data is shuffled, unless there is a sampler
    or batch_sampler. For ray, set local_shuffle_buffer_size.

    names is for datasets that return tuples, with a name for each value. nodes is a list of
    functions to run on each sample, with the same options as nodes of a pipeline: fn, inputs,
    output and train_only. keep has the names of values that go into the batch. transform is
    applied to each batch, after all of these. nodes and keep need a dataset with an index.

    Up to skip_errors samples that fail to load are skipped with a warning, 100 by default.
    0 turns it off. Those that raise SkipSample are always skipped, without a limit. Not for
    streaming and ray datasets, where any error stops the run.

    Other arguments such as batch_size are passed on to the loader. train_dataloader and
    val_dataloader are for arguments that differ between the two.

    train can be a list with one dataset for each training phase, see
    SwitchDataLoaderScheduler. Switching phase only takes effect with
    reload_dataloaders_every_n_epochs=1 in the trainer.
    """

    def __init__(
        self,
        train: Any,
        val: Any = None,
        *,
        train_dataloader: Mapping[str, Any] | None = None,
        val_dataloader: Mapping[str, Any] | None = None,
        names: str | Iterable[str] | None = None,
        nodes: Iterable[Mapping[str, Any]] | None = None,
        keep: Iterable[str] | None = None,
        transform: Callable[[Any], Any] | None = None,
        **options: Any,
    ):
        super().__init__()
        if isinstance(train, (list, tuple, ListConfig)) and not is_rows(train):
            self.train_datasets = list(train)
        else:
            self.train_datasets = [train]
        self.train_dataset = self.train_datasets[0]
        self.val_dataset = val
        self.nodes = [make_data_node(item) for item in nodes or ()]
        self.keep = [keep] if isinstance(keep, str) else keep
        self.name_sample = None
        self.transform = plain_partial(transform)
        if names is not None:
            if self.nodes or keep is not None:
                self.name_sample = NameValues(names)
            else:
                self.transform = NameValues(names, self.transform)
        self.train_options = options | dict(train_dataloader or {})
        self.val_options = options | dict(val_dataloader or {})
        if "local_shuffle_buffer_size" not in self.train_options and any(
            hasattr(dataset, "iter_torch_batches") for dataset in self.train_datasets
        ):
            logger.warning(
                "training data from ray is not shuffled. Set local_shuffle_buffer_size, "
                "or set it to null if the order is fine."
            )

    def set_phase(self, phase: int) -> None:
        if phase >= len(self.train_datasets):
            logger.warning(f"no dataset for phase {phase}, keeping current one")
            return
        self.train_dataset = self.train_datasets[phase]

    def make_loader(
        self, dataset: Any, options: Mapping[str, Any], train: bool
    ) -> Iterable[Any]:
        trainer = self.trainer
        progress: dict[str, Any] = {}
        if trainer is not None:
            progress = {
                "get_epoch": lambda: trainer.current_epoch,
                "rank": trainer.global_rank,
                "world_size": trainer.world_size,
            }
        add_nodes = None
        if self.nodes or self.keep is not None:
            calls = [call for call, train_only in self.nodes if train or not train_only]
            add_nodes = partial(
                NodeDataset, calls=calls, keep=self.keep, name_values=self.name_sample
            )
        return make_loader(
            dataset,
            train=train,
            transform=self.transform,
            add_nodes=add_nodes,
            **progress,
            **options,
        )

    def train_dataloader(self):
        return self.make_loader(self.train_dataset, self.train_options, True)

    def val_dataloader(self):
        if self.val_dataset is None:
            return []
        return self.make_loader(self.val_dataset, self.val_options, False)
