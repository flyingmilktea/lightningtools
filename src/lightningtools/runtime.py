"""Run pipelines written by lightningtools.export. Only depends on torch."""

import importlib
import inspect
import json
from functools import partial
from pathlib import Path

import torch
from torch.export.passes import move_to_device_pass

MANIFEST = "manifest.json"
FORMAT_VERSION = 1


def call_sampler(sampler, network, values):
    parameters = inspect.signature(sampler).parameters
    if all(p.kind is not p.VAR_KEYWORD for p in parameters.values()):
        # the first one is the network
        names = list(parameters)[1:]
        values = {k: v for k, v in values.items() if k in names}
    result = sampler(network, **values)
    return result if isinstance(result, dict) else {"sample": result}


class InferencePipeline:
    """Runs exported steps in order. Each step sees the inputs and all previous outputs."""

    def __init__(self, path, manifest, device=None):
        self.steps = []
        for step in manifest["steps"]:
            program = torch.export.load(Path(path) / step["file"])
            if device is not None:
                program = move_to_device_pass(program, device)
            network = partial(self.run_graph, step, program.module())
            self.steps.append((network, load_sampler(step["sampler"])))

    @staticmethod
    def run_graph(step, graph, /, **values):
        missing = [name for name in step["inputs"] if name not in values]
        if missing:
            raise KeyError(
                f"{step['name']} needs {missing}, but only {sorted(values)} are available."
            )
        return graph({name: values[name] for name in step["inputs"]})

    @torch.no_grad()
    def __call__(self, /, **inputs):
        outputs = {}
        for network, sampler in self.steps:
            values = inputs | outputs
            if sampler is None:
                outputs |= network(**values)
            else:
                outputs |= call_sampler(sampler, network, values)
        return outputs


def load_sampler(config):
    if config is None:
        return None
    module, _, name = config["target"].rpartition(".")
    return partial(getattr(importlib.import_module(module), name), **config["kwargs"])


def load(path, device=None):
    """Load a folder written by lightningtools.export.

    Imports the sampler functions named in it, so only load folders you trust.
    """
    manifest = json.loads((Path(path) / MANIFEST).read_text(encoding="utf8"))
    if manifest["format"] != FORMAT_VERSION:
        raise ValueError(
            f"{path} uses format {manifest['format']}, expected {FORMAT_VERSION}."
        )
    return InferencePipeline(path, manifest, device)
