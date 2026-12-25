"""Export the inference pipeline of a trained module, to be run without training code."""

import json
import shutil
import tempfile
from functools import partial
from pathlib import Path
from typing import Any

import hydra
import torch
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from lightningtools.runtime import (
    FORMAT_VERSION,
    MANIFEST,
    InferencePipeline,
    call_sampler,
)
from lightningtools.simple import BoundCall
from lightningtools.trainer import load_pretrained_module


class Step(torch.nn.Module):
    """One pipeline item as a module, holding only the given submodules."""

    def __init__(self, call, modules):
        super().__init__()
        self.call = call
        self.weights = torch.nn.ModuleDict(modules)

    def forward(self, inputs):
        return self.call(**inputs)


def describe_sampler(sampler):
    if sampler is None:
        return None
    fn, args, kwargs = sampler, (), {}
    if isinstance(sampler, partial):
        fn, args, kwargs = sampler.func, sampler.args, sampler.keywords
    kwargs = {
        k: OmegaConf.to_container(v) if OmegaConf.is_config(v) else v
        for k, v in kwargs.items()
    }
    name = getattr(fn, "__qualname__", "<")
    if args or "<" in name or "." in name or fn.__module__ == "__main__":
        raise ValueError(
            f"sampler {sampler} has to be a function in an importable module, with only "
            "keyword arguments set in config."
        )
    return {"target": f"{fn.__module__}.{name}", "kwargs": kwargs}


def record_step(call, sampler, values):
    """Run a step, also returning the inputs its network was first called with."""
    recorded = []

    def network(**kwargs):
        if not recorded:
            recorded.append(call.select(kwargs))
        return call(**kwargs)

    if sampler is None:
        outputs = network(**values)
    else:
        outputs = call_sampler(sampler, network, values)
    return outputs, recorded[0]


def trace_step(name, call, modules, inputs, dynamic):
    not_tensors = [k for k, v in inputs.items() if not isinstance(v, torch.Tensor)]
    if not_tensors:
        raise TypeError(f"{name} can only be exported with tensors, not {not_tensors}.")
    shapes: Any = {
        k: dict.fromkeys(
            dynamic.get(k, [0] if v.ndim else []), torch.export.Dim.DYNAMIC
        )
        for k, v in inputs.items()
    }

    def trace(modules):
        # DYNAMIC fails if a size gets fixed by the model, unlike AUTO
        return torch.export.export(
            Step(call, modules).eval(), (inputs,), dynamic_shapes=(shapes,)
        )

    program = trace(modules)
    # everything registered gets saved, so trace again with only modules that are used
    used_nodes = {
        n.name for n in program.graph.nodes if n.op == "placeholder" and n.users
    }
    signature = program.graph_signature
    weights = signature.inputs_to_parameters | signature.inputs_to_buffers
    used = {weights[k].split(".")[1] for k in used_nodes if k in weights}
    if used == set(modules):
        return program
    return trace({k: v for k, v in modules.items() if k in used})


def assert_same_outputs(expected, actual):
    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-3,
        atol=1e-4,
        msg=lambda msg: f"exported pipeline gives different results: {msg}",
    )


@torch.no_grad()
def export_pipeline(module, example, path, dynamic=None):
    """Write the inference pipeline of module to a new folder.

    example has one value for each input of the pipeline, with at least 2 samples.
    dynamic maps names of inputs, including those of networks inside samplers, to the
    dimensions that can change size. Defaults to the first one, the batch.
    """
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"{path} is not empty.")
    module = module.cpu().eval()
    dynamic = dynamic or {}
    steps = []
    outputs = {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp, torch.random.fork_rng():
        torch.manual_seed(0)
        for i, (name, fn, sampler) in enumerate(module.inference_steps):
            call = fn if isinstance(fn, BoundCall) else BoundCall(name, fn)
            described = describe_sampler(sampler)
            result, inputs = record_step(call, sampler, example | outputs)
            outputs |= result
            program = trace_step(name, call, module.pipeline_modules(), inputs, dynamic)
            file = f"{i}_{name}.pt2"
            torch.export.save(program, Path(tmp) / file)
            steps.append(
                {
                    "name": name,
                    "file": file,
                    "inputs": list(inputs),
                    "sampler": described,
                }
            )
        manifest = {
            "format": FORMAT_VERSION,
            "torch": torch.__version__,
            "steps": steps,
        }
        torch.manual_seed(0)
        assert_same_outputs(outputs, InferencePipeline(tmp, manifest)(**example))
        (Path(tmp) / MANIFEST).write_text(json.dumps(manifest, indent=2), "utf8")
        shutil.copytree(tmp, path, dirs_exist_ok=True)
    logger.info(f"exported {[step['name'] for step in steps]} to {path}")


def get_example(cfg, export_cfg):
    if export_cfg.get("example") is not None:
        # torch functions do not accept the list type of omegaconf
        return instantiate(export_cfg.example, _convert_="all")
    datamodule = instantiate(cfg.data_module.data_module)
    batch = next(iter(datamodule.val_dataloader()))
    return {
        k: v[:2].cpu() if isinstance(v, torch.Tensor) else v for k, v in batch.items()
    }


@hydra.main(
    config_path=str(Path.cwd()) + "/configs", config_name="config", version_base="1.3"
)
def main(cfg: DictConfig):
    if cfg.last_ckpt is None:
        raise ValueError("set last_ckpt to the checkpoint to export.")
    export_cfg = cfg.get("export") or OmegaConf.create()
    export_pipeline(
        load_pretrained_module(cfg, strict=True),
        get_example(cfg, export_cfg),
        export_cfg.get("dir", "export"),
        OmegaConf.to_container(export_cfg.get("dynamic") or OmegaConf.create()),
    )


if __name__ == "__main__":
    main()
