"""Run pipelines written by lightningtools.export. Only depends on torch, and on the code of
models that were exported as weights.
"""

import importlib
import inspect
import json
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any

import torch

from lightningtools.binding import BoundCall, MissingInputError

MANIFEST = "manifest.json"
FORMAT_VERSION = 2


def call_sampler(
    sampler: Callable[..., Any],
    network: Callable[..., dict[str, Any]],
    values: Mapping[str, Any],
) -> dict[str, Any]:
    parameters = inspect.signature(sampler).parameters
    if all(p.kind is not p.VAR_KEYWORD for p in parameters.values()):
        # the first one is the network
        names = list(parameters)[1:]
        values = {k: v for k, v in values.items() if k in names}
    result = sampler(network, **values)
    return result if isinstance(result, dict) else {"sample": result}


def load_object(path: str) -> Any:
    module, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module), name)


def build(config: Any) -> Any:
    """Create the object of a hydra config, without hydra."""
    if isinstance(config, list):
        return [build(value) for value in config]
    if not isinstance(config, dict):
        return config
    config = {k: build(v) for k, v in config.items()}
    if "_target_" not in config:
        return config
    fn = load_object(config.pop("_target_"))
    args = config.pop("_args_", [])
    config.pop("_convert_", None)
    if config.pop("_partial_", False):
        return partial(fn, *args, **config)
    return fn(*args, **config)


class ExportedNetwork:
    """One graph for each set of inputs that the network is called with."""

    def __init__(
        self,
        path: str | Path,
        step: Mapping[str, Any],
        device: str | torch.device | None,
    ):
        self.step = step
        self.graphs: list[tuple[list[str], Callable[..., Any]]] = []
        for item in step["programs"]:
            program: Any = torch.export.load(Path(path) / item["file"])
            if device is not None:
                # does not exist in versions of torch that can still be used to train
                from torch.export.passes import move_to_device_pass

                program = move_to_device_pass(program, device)
            # guards of torch 2.16 crash when several graphs run in turns. Sizes that
            # are not dynamic are checked separately, also without guards
            options: dict[str, Any] = {}
            if "check_guards" in inspect.signature(program.module).parameters:
                options["check_guards"] = len(step["programs"]) == 1
            graph = program.module(**options)
            self.graphs.append((item["inputs"], graph))
        # the one that uses the most inputs is preferred
        self.graphs.sort(key=lambda item: len(item[0]), reverse=True)

    def __call__(self, /, **values: Any) -> dict[str, Any]:
        values = {k: v for k, v in values.items() if v is not None}
        for inputs, graph in self.graphs:
            if set(inputs) <= set(values):
                break
        else:
            inputs, _ = self.graphs[-1]
            missing = [name for name in inputs if name not in values]
            raise MissingInputError(
                f"{self.step['name']} needs {missing}, but only {sorted(values)} are "
                "available."
            )
        ignored = (set(self.step["accepts"]) & set(values)) - set(inputs)
        if ignored:
            raise ValueError(
                f"{self.step['name']} was exported without {sorted(ignored)}. Export it "
                "with an example that uses them."
            )
        return graph({name: values[name] for name in inputs})


def load_weights(
    path: str | Path, step: Mapping[str, Any], device: str | torch.device | None
) -> BoundCall:
    """A step that was not exported as a graph, needs its original code."""
    if step["target"] is not None:
        return BoundCall(step["name"], load_object(step["target"]), **step["wiring"])
    module = build(step["config"])
    weights = torch.load(Path(path) / step["file"], "cpu", weights_only=True)
    module.load_state_dict(weights)
    module.eval()
    if device is not None:
        module.to(device)
    if "." in step["fn"]:
        fn = partial(load_object(step["fn"]), module)
    else:
        fn = module if step["fn"] == "forward" else getattr(module, step["fn"])
    return BoundCall(step["name"], fn, **step["wiring"])


class InferencePipeline:
    """Runs exported steps in order. Each step sees the inputs and all previous outputs."""

    def __init__(
        self,
        path: str | Path,
        manifest: Mapping[str, Any],
        device: str | torch.device | None = None,
    ):
        self.steps: list[tuple[Callable[..., Any], Callable[..., Any] | None]] = []
        for step in manifest["steps"]:
            load_network = ExportedNetwork if "programs" in step else load_weights
            network = load_network(path, step, device)
            self.steps.append((network, load_sampler(step["sampler"])))

    @torch.no_grad()
    def __call__(self, /, **inputs: Any) -> dict[str, Any]:
        outputs: dict[str, Any] = {}
        for network, sampler in self.steps:
            values = inputs | outputs
            if sampler is None:
                outputs |= network(**values)
            else:
                outputs |= call_sampler(sampler, network, values)
        return outputs


def load_sampler(config: Mapping[str, Any] | None) -> Callable[..., Any] | None:
    if config is None:
        return None
    return partial(load_object(config["target"]), **config["kwargs"])


def load(
    path: str | Path, device: str | torch.device | None = None
) -> InferencePipeline:
    """Load a folder written by lightningtools.export.

    Imports the samplers and models named in it, so only load folders you trust.
    """
    manifest = json.loads((Path(path) / MANIFEST).read_text(encoding="utf8"))
    if manifest["format"] != FORMAT_VERSION:
        raise ValueError(
            f"{path} uses format {manifest['format']}, expected {FORMAT_VERSION}."
        )
    return InferencePipeline(path, manifest, device)
