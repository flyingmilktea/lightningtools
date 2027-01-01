"""Skips samples that fail to load, up to a limit."""

import traceback
from collections.abc import Callable
from typing import Any, NamedTuple

from loguru import logger
from torch.utils.data import DataLoader, Dataset

from lightningtools.data.nodes import CONFIG_ERRORS


class Failure(NamedTuple):
    """Takes the place of a sample that failed to load."""

    index: str
    error: str
    details: str


class SkippingDataset(Dataset):
    """Returns a Failure for samples that raise an error.

    Samples are loaded in the workers, so failures are counted by SkippingLoader in the main
    process. The count is kept here because Lightning may replace the loader.
    """

    def __init__(self, dataset: Any, limit: int):
        self.dataset = dataset
        self.limit = limit
        self.failed: set[str] = set()

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: Any) -> Any:
        try:
            return self.dataset[index]
        except CONFIG_ERRORS:
            raise
        except Exception as error:  # noqa: BLE001
            notes = getattr(error, "__notes__", [])
            message = ", ".join([f"{type(error).__name__}: {error}", *notes])
            return Failure(str(index), message, traceback.format_exc())

    def __getitems__(self, indices: list[Any]) -> list[Any]:
        if hasattr(self.dataset, "__getitems__"):
            try:
                return self.dataset.__getitems__(indices)
            except Exception:  # noqa: BLE001, S110
                pass  # load them one by one to find which ones fail
        return [self[index] for index in indices]

    def record(self, failure: Failure) -> None:
        if failure.index in self.failed:
            return  # the same sample fails again in every epoch
        self.failed.add(failure.index)
        if len(self.failed) > self.limit:
            raise RuntimeError(
                f"more than {self.limit} samples failed to load, which is the limit set by "
                f"skip_errors. The last one is sample {failure.index}:\n{failure.details}"
            )
        logger.warning(f"skipped sample {failure.index}, {failure.error}")


class SkippingCollate:
    """Collates the samples that did load, and passes on the failures."""

    def __init__(self, collate_fn: Callable[[Any], Any]):
        self.collate_fn = collate_fn

    def __call__(self, samples: Any) -> tuple[Any, list[Failure]]:
        if isinstance(samples, Failure):  # with batch_size=None
            return None, [samples]
        if not isinstance(samples, list):
            return self.collate_fn(samples), []
        failures = [sample for sample in samples if isinstance(sample, Failure)]
        if failures:
            samples = [sample for sample in samples if not isinstance(sample, Failure)]
            if not samples:
                return None, failures
        return self.collate_fn(samples), failures


class SkippingLoader(DataLoader):
    """Reports failures. A batch without any sample left is replaced by its neighbour.

    Leaving it out would make the epoch shorter than len(loader). Lightning would then not
    validate at the end of it, and processes would wait for each other.
    """

    def __iter__(self):
        dataset: Any = self.dataset
        previous: tuple[Any] | None = None
        missing = 0
        failure = None
        for batch, failures in super().__iter__():
            for failure in failures:
                dataset.record(failure)
            if failures and batch is None:
                if previous is None:
                    missing += 1
                else:
                    yield previous[0]
                continue
            previous = (batch,)
            for _ in range(missing + 1):
                yield batch
            missing = 0
        if previous is None and failure is not None:
            raise RuntimeError(
                "every sample failed to load. The last one is sample "
                f"{failure.index}:\n{failure.details}"
            )
