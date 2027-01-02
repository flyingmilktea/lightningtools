"""Skips samples that raise SkipSample, and up to a limit those that fail to load."""

import traceback
from collections import Counter
from collections.abc import Callable
from typing import Any, NamedTuple

from loguru import logger
from torch.utils.data import DataLoader, Dataset

from lightningtools.data.nodes import CONFIG_ERRORS


class SkipSample(Exception):
    """Raise this while a sample is loaded to leave it out, with the reason as message. They
    do not count towards skip_errors, and the log has the number of samples per reason.
    """

    def __init__(self, reason: str = "no reason"):
        super().__init__(reason)
        self.reason = reason

    def __str__(self) -> str:
        # only shown where nothing catches it
        return (
            f"{self.reason}. SkipSample only works while a dataset with an index loads a "
            "sample, so not in collate_fn or transform, nor for streaming and ray datasets."
        )


class Failure(NamedTuple):
    """Takes the place of a sample that failed to load."""

    index: str
    error: str
    details: str


class Skipped(NamedTuple):
    """Takes the place of a sample that was left out on purpose."""

    index: str
    reason: str


MISSING = (Failure, Skipped)


class SkippingDataset(Dataset):
    """Returns Skipped for samples that raise SkipSample, and Failure for those that raise
    another error, unless limit is 0.

    Samples are loaded in the workers, so both are counted by SkippingLoader in the main
    process. The count is kept here because Lightning may replace the loader.
    """

    def __init__(self, dataset: Any, limit: int):
        self.dataset = dataset
        self.limit = limit
        self.failed: set[str] = set()
        self.reasons: dict[str, str] = {}  # by index of skipped samples
        self.reported = 0

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: Any) -> Any:
        try:
            return self.dataset[index]
        except SkipSample as error:
            return Skipped(str(index), error.reason)
        except CONFIG_ERRORS:
            raise
        except Exception as error:
            if not self.limit:
                raise
            notes = getattr(error, "__notes__", [])
            message = ", ".join([f"{type(error).__name__}: {error}", *notes])
            return Failure(str(index), message, traceback.format_exc())

    def __getitems__(self, indices: list[Any]) -> list[Any]:
        if hasattr(self.dataset, "__getitems__"):
            try:
                return self.dataset.__getitems__(indices)
            except Exception as error:
                if not self.limit and not isinstance(error, SkipSample):
                    raise
                # load them one by one to find which ones fail
        return [self[index] for index in indices]

    def record(self, failure: Failure | Skipped) -> None:
        if isinstance(failure, Skipped):
            self.reasons[failure.index] = failure.reason
            return
        if failure.index in self.failed:
            return  # the same sample fails again in every epoch
        self.failed.add(failure.index)
        if len(self.failed) > self.limit:
            raise RuntimeError(
                f"more than {self.limit} samples failed to load, which is the limit set by "
                f"skip_errors. The last one is sample {failure.index}:\n{failure.details}"
            )
        logger.warning(f"skipped sample {failure.index}, {failure.error}")

    def describe_reasons(self) -> str:
        counts = Counter(self.reasons.values()).most_common()
        return ", ".join(f"{reason} ({count})" for reason, count in counts)

    def report(self) -> None:
        """One line for all samples skipped on purpose, if there are new ones."""
        if len(self.reasons) == self.reported:
            return
        self.reported = len(self.reasons)
        total = f" of {len(self)}" if hasattr(self.dataset, "__len__") else ""
        logger.info(
            f"skipped {self.reported}{total} samples: {self.describe_reasons()}"
        )


class SkippingCollate:
    """Collates the samples that did load, and passes on the others."""

    def __init__(self, collate_fn: Callable[[Any], Any]):
        self.collate_fn = collate_fn

    def __call__(self, samples: Any) -> tuple[Any, list[Failure | Skipped]]:
        if isinstance(samples, MISSING):  # with batch_size=None
            return None, [samples]
        if not isinstance(samples, list):
            return self.collate_fn(samples), []
        failures = [sample for sample in samples if isinstance(sample, MISSING)]
        if failures:
            samples = [sample for sample in samples if not isinstance(sample, MISSING)]
            if not samples:
                return None, failures
        return self.collate_fn(samples), failures


class SkippingLoader(DataLoader):
    """Counts missing samples. A batch without any sample left is replaced by its neighbour.

    Leaving it out would make the epoch shorter than len(loader). Lightning would then not
    validate at the end of it, and processes would wait for each other.
    """

    def __iter__(self):
        try:
            yield from self.batches()
        finally:  # also if only a part of the epoch is used
            dataset: Any = self.dataset
            dataset.report()

    def batches(self):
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
        if previous is not None or failure is None:
            return
        if not dataset.failed:
            raise RuntimeError(
                f"every sample was skipped: {dataset.describe_reasons()}"
            )
        last = (
            ""
            if isinstance(failure, Skipped)
            else (f" The last one is sample {failure.index}:\n{failure.details}")
        )
        raise RuntimeError(f"every sample failed to load.{last}")
