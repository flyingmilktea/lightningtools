"""Short config form for the common case of one model and one optimizer."""

import inspect

import munch
import torch

OPTIMIZER_NAME = "main"
RESERVED_LOSS_NAMES = {"loss"}  # used for the total


def bind_inputs(name, fn, inputs=None):
    """Call fn with values picked from the batch and previous outputs.

    inputs maps argument names of fn to names of values. Without it, arguments are
    matched by name.
    """
    if inputs:
        required = optional = dict(inputs)
        takes_everything = False
    else:
        # signature of a module itself is always (*args, **kwargs)
        signature = inspect.signature(
            fn.forward if isinstance(fn, torch.nn.Module) else fn
        )
        kinds = {k: p.kind for k, p in signature.parameters.items()}
        takes_everything = inspect.Parameter.VAR_KEYWORD in kinds.values()
        variadic = (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
        optional = {k: k for k, kind in kinds.items() if kind not in variadic}
        required = {
            k: k
            for k in optional
            if signature.parameters[k].default is inspect.Parameter.empty
        }

    def call(**kwargs):
        missing = [value for value in required.values() if value not in kwargs]
        if missing:
            raise KeyError(
                f"{name} needs {missing}, but only {sorted(kwargs)} are available. "
                "Map its arguments with `inputs`."
            )
        if takes_everything:
            return fn(**kwargs)
        return fn(**{k: kwargs[v] for k, v in optional.items() if v in kwargs})

    return call


def expand_model(model, inputs=None, output=None):
    call = bind_inputs("model", model, inputs)

    def run(**kwargs):
        result = call(**kwargs)
        if output is not None:
            return {output: result}
        if isinstance(result, dict):
            return result
        raise TypeError("model does not return a dict, name its result with `output`.")

    return run


def expand_loss(name, fn, inputs=None):
    call = bind_inputs(f"loss {name}", fn, inputs)

    def run(**kwargs):
        result = call(**kwargs)
        return result if isinstance(result, dict) else {name: result}

    return run


def expand_simple_config(model, loss, inputs=None, output=None):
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
            "methods": {"run": expand_model(model, inputs, output)},
        }
    }
    loss_functions = {}
    for name, item in loss.items():
        item = {"fn": item} if callable(item) else dict(item)
        fn = item.pop("fn")
        scale = item.pop("scale", 1)
        loss_functions[name] = {
            "loss_fn": expand_loss(name, fn, **item),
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
        "inference_pipeline": pipeline,
    }
    loss_cfg = {
        "loss_functions": loss_functions,
        "loss_sets": {"default": {OPTIMIZER_NAME: names, "val": names}},
    }
    return munch.munchify(model_cfg), munch.munchify(loss_cfg)
