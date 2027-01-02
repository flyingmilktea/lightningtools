"""Runs a list of functions on each sample, such as loading a file and trimming it."""

from collections.abc import Callable, Iterable, Mapping
from functools import partial
from typing import Any

from torch.utils.data import Dataset

from lightningtools._notes import add_note
from lightningtools.binding import BoundCall, MissingInputError, WrongResultError
from lightningtools.config import CALL_OPTIONS, as_function, check_options, drop_null

# caused by the config, so they are the same for every sample
CONFIG_ERRORS = (MissingInputError, WrongResultError)


def plain_partial(fn: Any) -> Any:
    """Those made by hydra 1.4 cannot be sent to workers."""
    if isinstance(fn, partial) and type(fn) is not partial:
        return partial(fn.func, *fn.args, **fn.keywords)
    return fn


def make_data_node(item: Any) -> tuple[BoundCall, bool]:
    """What to call, and whether it is only for training."""
    if not isinstance(item, Mapping):
        raise ValueError(  # noqa: TRY004
            f"each of `nodes` in data is a dict such as {{fn: {item}}}."
        )
    item = drop_null(item)
    check_options(item, CALL_OPTIONS | {"train_only"}, f"data node {item.get('fn')}")
    if "fn" not in item:
        raise ValueError(f"data node {item} needs `fn`, the path of a function.")
    train_only = item.pop("train_only", False)
    fn = plain_partial(as_function(item.pop("fn")))
    original = fn.func if isinstance(fn, partial) else fn
    name = getattr(original, "__name__", type(original).__name__)
    return BoundCall(f"data node {name}", fn, **item), train_only


class NodeDataset(Dataset):
    """Runs calls in order on each sample of dataset. Each one sees the values of the sample
    and all previous outputs. keep has the names to return, or None for everything.
    """

    def __init__(
        self,
        dataset: Any,
        calls: Iterable[BoundCall] = (),
        keep: Iterable[str] | None = None,
        name_values: Callable[[Any], Any] | None = None,
    ):
        self.dataset = dataset
        self.calls = list(calls)
        self.keep = None if keep is None else list(keep)
        self.name_values = name_values
        self.is_checked = False

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: Any) -> dict[str, Any]:
        sample = self.dataset[index]
        if self.name_values is not None:
            try:
                sample = self.name_values(sample)
            except ValueError as error:
                raise WrongResultError(str(error)) from None
        if not isinstance(sample, Mapping):
            raise WrongResultError(
                f"samples have to be a dict, not a {type(sample).__name__}. Name the "
                "values with `names` in `data`."
            )
        values = dict(sample)
        # optional arguments that had no value yet, by name of value
        unset: dict[str, str] = {}
        for call in self.calls:
            try:
                result = call(**values)
            except CONFIG_ERRORS:
                raise
            except Exception as error:
                add_note(error, f"in {call.name}")
                raise
            if not self.is_checked:
                check_order(call, values, result, unset)
            values |= result
        self.is_checked = True
        if self.keep is None:
            return values
        if missing := [name for name in self.keep if name not in values]:
            raise MissingInputError(
                f"`keep` of data has {missing}, but only {sorted(values)} are available."
            )
        return {name: values[name] for name in self.keep}


def check_order(
    call: BoundCall,
    values: Mapping[str, Any],
    result: Mapping[str, Any],
    unset: dict[str, str],
) -> None:
    """An optional argument would silently stay unset if its value comes too late."""
    for name in result:
        if name in unset:
            raise WrongResultError(
                f"{unset[name]} can use `{name}`, but {call.name} only returns it later. "
                "Change their order, or set `inputs` to the arguments it should get."
            )
    for argument, name in call.inputs.items():
        if argument not in call.required and not (name in values or name in result):
            unset.setdefault(name, call.name)
