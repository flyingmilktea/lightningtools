"""Short config form for the common case of one model and one optimizer."""

import inspect

import munch
import torch

OPTIMIZER_NAME = "main"
RESERVED_LOSS_NAMES = {"loss"}  # used for the total


class BoundCall:
    """Calls fn with values picked from the batch and previous outputs, returns a dict.

    inputs maps argument names of fn to names of values. Without it, arguments are
    matched by name. output names the result, default_output only does so if the result
    is not a dict yet.
    """

    def __init__(self, name, fn, inputs=None, output=None, default_output=None):
        self.name = name
        self.fn = fn
        self.output = output
        self.default_output = default_output
        self.takes_everything = False
        if inputs:
            self.inputs = dict(inputs)
            self.required = set(self.inputs)
            return
        # signature of a module itself is always (*args, **kwargs)
        parameters = inspect.signature(
            fn.forward if isinstance(fn, torch.nn.Module) else fn
        ).parameters.values()
        self.takes_everything = any(p.kind is p.VAR_KEYWORD for p in parameters)
        named = [
            p for p in parameters if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
        ]
        self.inputs = {p.name: p.name for p in named}
        self.required = {p.name for p in named if p.default is p.empty}

    def select(self, values):
        """The part of values that is used."""
        if self.takes_everything:
            return values
        return {v: values[v] for v in self.inputs.values() if v in values}

    def __call__(self, /, **values):
        missing = [
            v for k, v in self.inputs.items() if k in self.required and v not in values
        ]
        if missing:
            raise KeyError(
                f"{self.name} needs {missing}, but only {sorted(values)} are available. "
                "Map its arguments with `inputs`."
            )
        if self.takes_everything:
            result = self.fn(**values)
        else:
            result = self.fn(
                **{k: values[v] for k, v in self.inputs.items() if v in values}
            )
        if self.output is not None:
            return {self.output: result}
        if isinstance(result, dict):
            return result
        if self.default_output is not None:
            return {self.default_output: result}
        raise TypeError(f"{self.name} does not return a dict, name its result.")


def expand_simple_config(model, loss, inputs=None, output=None, sampler=None):
    """Expand to the full model and lossfuncs config, with a single optimizer.

    loss maps names to either a function, or a dict of fn, inputs and scale.
    """
    if not loss:
        raise ValueError("`loss` needs at least one loss function.")
    if reserved := RESERVED_LOSS_NAMES & set(loss):
        raise ValueError(f"{reserved} cannot be used as loss names.")

    modules = {
        "model": {
            "modules": {"model": model},
            "methods": {"run": BoundCall("model", model, inputs, output)},
        }
    }
    loss_functions = {}
    for name, item in loss.items():
        item = {"fn": item} if callable(item) else dict(item)
        fn = item.pop("fn")
        scale = item.pop("scale", 1)
        loss_functions[name] = {
            "loss_fn": BoundCall(f"loss {name}", fn, default_output=name, **item),
            "scale": scale,
        }
        if isinstance(fn, torch.nn.Module):
            # registered to move its weights to the right device and train them
            modules[f"loss_{name}"] = {"modules": {f"loss_{name}": fn}, "methods": {}}

    pipeline = [{"module": "model", "fn": "run"}]
    names = list(loss_functions)
    model_cfg = {
        "modules": modules,
        "pipelines": {"default": {OPTIMIZER_NAME: pipeline}},
        "inference_pipeline": [{"module": "model", "fn": "run", "sampler": sampler}],
    }
    loss_cfg = {
        "loss_functions": loss_functions,
        "loss_sets": {"default": {OPTIMIZER_NAME: names, "val": names}},
    }
    return munch.munchify(model_cfg), munch.munchify(loss_cfg)
