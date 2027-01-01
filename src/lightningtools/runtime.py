"""Run pipelines written by lightningtools.export. Only depends on torch, and on the code of
models that were exported as weights.
"""

import importlib
import inspect
import json
import warnings
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from typing import Any

import torch

from lightningtools.binding import BoundCall, MissingInputError

MANIFEST = "manifest.json"
FORMAT_VERSION = 1


def get_settings(sampler: Callable[..., Any]) -> set[str]:
    """Arguments that have a default or are set in the config. All others are inputs."""
    parameters = inspect.signature(sampler).parameters
    settings = {k for k, p in parameters.items() if p.default is not p.empty}
    if isinstance(sampler, partial):
        settings |= set(sampler.keywords)
    return settings


def reads_input(sampler: Callable[..., Any], name: str) -> bool:
    parameters = inspect.signature(sampler).parameters
    network_name, *names = parameters
    takes_everything = any(p.kind is p.VAR_KEYWORD for p in parameters.values())
    if name == network_name or name in get_settings(sampler):
        return False
    return name in names or takes_everything


def call_sampler(
    sampler: Callable[..., Any],
    network: Callable[..., dict[str, Any]],
    values: Mapping[str, Any],
    settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """values are never used for settings, since a batch can have the same names. Those
    in settings replace the ones of the config.
    """
    inputs = {k: v for k, v in values.items() if reads_input(sampler, k)}
    changed = {k: v for k, v in (settings or {}).items() if k in get_settings(sampler)}
    result = sampler(network, **inputs, **changed)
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
        node: Mapping[str, Any],
        device: str | torch.device | None,
    ):
        self.node = node
        self.graphs: list[tuple[list[str], Callable[..., Any]]] = []
        for item in node["programs"]:
            program: Any = torch.export.load(Path(path) / item["file"])
            if device is not None:
                # does not exist in versions of torch that can still be used to train
                from torch.export.passes import move_to_device_pass

                program = move_to_device_pass(program, device)
            # guards of torch 2.16 crash when several graphs run in turns. Sizes that
            # are not dynamic are checked separately, also without guards
            options: dict[str, Any] = {}
            if "check_guards" in inspect.signature(program.module).parameters:
                options["check_guards"] = len(node["programs"]) == 1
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
                f"{self.node['name']} needs {missing}, but only {sorted(values)} are "
                "available."
            )
        ignored = (set(self.node["accepts"]) & set(values)) - set(inputs)
        if ignored:
            raise ValueError(
                f"{self.node['name']} was exported without {sorted(ignored)}. Export it "
                "with an example that uses them."
            )
        return graph({name: values[name] for name in inputs})


def load_weights(
    path: str | Path, node: Mapping[str, Any], device: str | torch.device | None
) -> BoundCall:
    """Load a node that was not exported as a graph, which needs its original code."""
    if node["target"] is not None:
        return BoundCall(node["name"], load_object(node["target"]), **node["wiring"])
    module = build(node["config"])
    weights = torch.load(Path(path) / node["file"], "cpu", weights_only=True)
    if isinstance(module, dict):  # from a constructor
        for name, part in module["modules"].items():
            part.load_state_dict(weights[name])
            part.eval().to(device)
        return BoundCall(node["name"], module["methods"][node["fn"]], **node["wiring"])
    module.load_state_dict(weights)
    module.eval().to(device)
    if "." in node["fn"]:
        fn = partial(load_object(node["fn"]), module)
    else:
        fn = module if node["fn"] == "forward" else getattr(module, node["fn"])
    return BoundCall(node["name"], fn, **node["wiring"])


class InferencePipeline:
    """Runs exported nodes in order. Each one sees the inputs and all previous outputs."""

    def __init__(
        self,
        path: str | Path,
        manifest: Mapping[str, Any],
        device: str | torch.device | None = None,
    ):
        self.nodes: list[tuple[Callable[..., Any], Callable[..., Any] | None]] = []
        for node in manifest["nodes"]:
            load_network = ExportedNetwork if "programs" in node else load_weights
            network = load_network(path, node, device)
            self.nodes.append((network, load_sampler(node["sampler"])))

    @torch.no_grad()
    def __call__(
        self, /, *, settings: Mapping[str, Any] | None = None, **inputs: Any
    ) -> dict[str, Any]:
        """settings replaces arguments of samplers, such as {"steps": 50}."""
        known: set[str] = set()
        for _, sampler in self.nodes:
            known |= set() if sampler is None else get_settings(sampler)
        if unknown := sorted(set(settings or ()) - known):
            raise ValueError(
                f"{unknown} are not settings of a sampler, pick from {sorted(known)}."
            )
        for name in sorted(known & set(inputs)):
            warnings.warn(
                f"`{name}` is also a setting of a sampler, which inputs do not change. "
                f"Use settings={{'{name}': ...}} for that.",
                stacklevel=3,  # no_grad adds a level
            )
        outputs: dict[str, Any] = {}
        for network, sampler in self.nodes:
            values = {**inputs, **outputs}
            if sampler is None:
                outputs |= network(**values)
            else:
                outputs |= call_sampler(sampler, network, values, settings)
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
            f"{path} uses format {manifest['format']}, expected {FORMAT_VERSION}. "
            "Export it again with this version of lightningtools."
        )
    return InferencePipeline(path, manifest, device)
