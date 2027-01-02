"""Calls functions with arguments picked by name. Only depends on torch."""

import difflib
import inspect
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from typing import Any

import torch


class MissingInputError(KeyError):
    def __init__(
        self, message: str, missing: Iterable[str] = (), is_misspelled: bool = False
    ):
        super().__init__(message)
        self.missing = list(missing)
        self.is_misspelled = is_misspelled

    def __str__(self):
        return self.args[0]  # KeyError would show it quoted


class WrongResultError(TypeError):
    """A function returned something that does not fit its settings."""


def suggest(name: str, names: Iterable[str]) -> str | None:
    """The one of names that is probably meant."""
    return next(iter(difflib.get_close_matches(name, map(str, names), 1)), None)


class BoundCall:
    """Calls fn with values picked from the batch and previous outputs, returns a dict.

    inputs maps argument names of fn to names of values. Other arguments are matched by
    name, optional ones only without inputs, and not those already set in a partial.
    output names the result, default_output only does so if the result is not a dict yet.
    """

    def __init__(
        self,
        name: str,
        fn: Callable[..., Any],
        inputs: Mapping[str, str] | None = None,
        output: str | None = None,
        default_output: str | None = None,
    ):
        self.name = name
        # to build the same call again after export
        self.wiring = {
            "inputs": None if inputs is None else dict(inputs),
            "output": output,
        }
        self.fn = fn
        self.output = output
        self.default_output = default_output
        self.inputs = dict(inputs or {})
        self.required = set(self.inputs)
        self.takes_everything = False
        # a partial of a partial is merged into one
        self.preset = set(fn.keywords) if isinstance(fn, partial) else set()
        try:
            # signature of a module itself is always (*args, **kwargs)
            parameters = inspect.signature(
                fn.forward if isinstance(fn, torch.nn.Module) else fn
            ).parameters.values()
        except ValueError:  # some functions of torch do not have one
            if not inputs:
                raise ValueError(
                    f"{name} does not tell its argument names, set `inputs`."
                ) from None
            return
        self.takes_everything = not inputs and any(
            p.kind is p.VAR_KEYWORD for p in parameters
        )
        names = {p.name for p in parameters if p.kind is not p.VAR_POSITIONAL}
        if not any(p.kind is p.VAR_KEYWORD for p in parameters):
            for argument in self.inputs:
                if argument not in names:
                    match = suggest(argument, names)
                    raise ValueError(
                        f"{name} does not take `{argument}`, which is set in `inputs`, "
                        + (
                            f"did you mean `{match}`?"
                            if match
                            else f"only {sorted(names)}."
                        )
                    )
        for p in parameters:
            if p.kind in (p.VAR_KEYWORD, p.VAR_POSITIONAL) or p.name in self.inputs:
                continue
            if p.name in self.preset:
                continue
            is_required = p.default is p.empty
            if is_required and p.kind is not p.POSITIONAL_ONLY:
                self.required.add(p.name)
            if (is_required or not inputs) and p.kind is not p.POSITIONAL_ONLY:
                self.inputs[p.name] = p.name

    def reads(self, name: str) -> bool:
        if self.takes_everything:
            return name not in self.preset
        return name in self.inputs.values()

    def select(self, values: dict[str, Any]) -> dict[str, Any]:
        """The part of values that is used."""
        if self.takes_everything:
            return {k: v for k, v in values.items() if k not in self.preset}
        return {v: values[v] for v in self.inputs.values() if v in values}

    def __call__(self, /, **values: Any) -> dict[str, Any]:
        missing = [
            v for k, v in self.inputs.items() if k in self.required and v not in values
        ]
        if missing:
            matches = [m for v in missing if (m := suggest(v, values))]
            raise MissingInputError(
                f"{self.name} needs {missing}, but only {sorted(values)} are available. "
                + (f"Did you mean {matches}?" if matches else "")
                + ("" if matches else "Map its arguments with `inputs`."),
                missing,
                bool(matches),
            )
        if self.takes_everything:
            result = self.fn(**self.select(values))
        else:
            result = self.fn(
                **{k: values[v] for k, v in self.inputs.items() if v in values}
            )
        if self.output is not None:
            if isinstance(result, Mapping) and self.output in result:
                raise WrongResultError(
                    f"{self.name} already returns a dict with `{self.output}` in it, "
                    "remove `output`."
                )
            return {self.output: result}
        if isinstance(result, Mapping):
            return dict(result)
        if self.default_output is not None:
            return {self.default_output: result}
        raise WrongResultError(f"{self.name} does not return a dict, name its result.")
