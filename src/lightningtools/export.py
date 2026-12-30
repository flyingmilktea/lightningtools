"""Export the inference pipeline of a trained module, to be run without training code."""

import inspect
import json
import shutil
import tempfile
from collections.abc import Callable, Iterable, Mapping
from functools import partial
from pathlib import Path
from typing import Any

import torch
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from torch.utils._pytree import tree_map

from lightningtools._notes import add_note
from lightningtools.binding import BoundCall
from lightningtools.cli import build_data, hydra_entry_point
from lightningtools.config import MODEL_NAME
from lightningtools.loading import (
    average_checkpoints,
    find_checkpoints,
    load_pretrained_module,
)
from lightningtools.runtime import (
    FORMAT_VERSION,
    MANIFEST,
    call_sampler,
    load,
)
from lightningtools.trainer import BaseLightningModule

Modules = Mapping[str, torch.nn.Module]
Values = dict[str, Any]


class ExportedNode(torch.nn.Module):
    """One node of a pipeline as a module, holding only the given submodules."""

    def __init__(self, call: BoundCall, modules: Modules):
        super().__init__()
        self.call = call
        self.weights = torch.nn.ModuleDict(dict(modules))

    def forward(self, inputs: Values) -> Values:
        return self.call(**inputs)


def import_path(fn: Any, what: str) -> str:
    name = getattr(fn, "__qualname__", "<")
    if "<" in name or "." in name or fn.__module__ == "__main__":
        raise ValueError(f"{what} has to be a function in an importable module.")
    return f"{fn.__module__}.{name}"


def describe_sampler(sampler: Any) -> dict[str, Any] | None:
    if sampler is None:
        return None
    fn, args, kwargs = sampler, (), {}
    if isinstance(sampler, partial):
        fn, args, kwargs = sampler.func, sampler.args, sampler.keywords
    kwargs = {
        k: OmegaConf.to_container(v) if OmegaConf.is_config(v) else v
        for k, v in kwargs.items()
    }
    if args:
        raise ValueError(f"set the arguments of sampler {sampler} by name.")
    if not inspect.isfunction(fn):
        raise ValueError(
            f"the sampler {type(fn).__name__} is an object, but only functions can be "
            "exported. Write it as a function, with its settings as arguments."
        )
    return {"target": import_path(fn, f"sampler {sampler}"), "kwargs": kwargs}


def record_node(
    call: BoundCall, sampler: Callable[..., Any] | None, values: Values
) -> tuple[Values, list[Values]]:
    """Run a node and return its outputs, with example inputs of its network to trace.

    Samplers can call the network with different sets of inputs, for example without a
    cache at first. There is one example for each set, from the first call that uses it.
    """
    recorded: dict[frozenset[str], Values] = {}

    def network(**kwargs):
        inputs = {k: v for k, v in call.select(kwargs).items() if v is not None}
        recorded.setdefault(frozenset(inputs), inputs)
        return call(**kwargs)

    if sampler is None:
        outputs = network(**values)
    else:
        outputs = call_sampler(sampler, network, values)
    return outputs, list(recorded.values())


def dynamic_shapes(name: str, value: Any, dims: Iterable[int], is_first: bool) -> Any:
    def shape(tensor):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} has to be a tensor to export, not {type(tensor)}.")
        return {
            # DYNAMIC fails if a size gets fixed by the model, unlike AUTO
            dim: torch.export.Dim.DYNAMIC
            for dim in dims
            # later calls can have a fixed size of 1, such as one new token
            if dim < tensor.ndim and (is_first or tensor.shape[dim] != 1)
        }

    return tree_map(shape, value)


def trace_node(
    call: BoundCall,
    modules: Modules,
    inputs: Values,
    dynamic: Mapping[str, Iterable[int]],
    is_first: bool = True,
) -> torch.export.ExportedProgram:
    shapes: Any = {
        k: dynamic_shapes(k, v, dynamic.get(k, [0]), is_first)
        for k, v in inputs.items()
    }

    def trace(modules):
        return torch.export.export(
            ExportedNode(call, modules).eval(),
            (inputs,),
            dynamic_shapes=(shapes,),
            strict=False,  # the default since torch 2.7
        )

    program = trace(modules)
    # all modules in the node get saved, so trace again with only those that are used
    used_inputs = {
        n.name for n in program.graph.nodes if n.op == "placeholder" and n.users
    }
    signature = program.graph_signature
    weights = signature.inputs_to_parameters | signature.inputs_to_buffers
    used = {weights[k].split(".")[1] for k in used_inputs if k in weights}
    if used == set(modules):
        return program
    return trace({k: v for k, v in modules.items() if k in used})


def export_graphs(
    name: str,
    call: BoundCall,
    modules: Modules,
    variants: Iterable[Values],
    dynamic: Mapping[str, Iterable[int]],
    path: Path,
    prefix: str,
) -> dict[str, Any]:
    programs = []
    for i, inputs in enumerate(variants):
        try:
            program = trace_node(call, modules, inputs, dynamic, is_first=i == 0)
        except Exception as error:
            add_note(
                error,
                f"{name} cannot be exported as a graph. Fix the above, or set "
                f"`export.fallback: [{name}]` to save its weights instead, which needs "
                "the code of the model to run.",
            )
            raise
        file = f"{prefix}.pt2" if i == 0 else f"{prefix}_{i}.pt2"
        torch.export.save(program, path / file)
        programs.append({"file": file, "inputs": list(inputs)})
    accepts = [] if call.takes_everything else list(call.inputs.values())
    return {"programs": programs, "accepts": accepts}


def export_weights(
    name: str, call: BoundCall, configs: Mapping[str, Any], path: Path, prefix: str
) -> dict[str, Any]:
    fn: Any = call.fn
    if isinstance(fn, partial) and isinstance(fn.args[0], torch.nn.Module):
        module, method = fn.args[0], import_path(fn.func, name)
    else:
        module = getattr(fn, "__self__", fn)
        method = "forward" if fn is module else getattr(fn, "__name__", None)
    if not isinstance(module, torch.nn.Module):
        return {"target": import_path(fn, name), "wiring": call.wiring}
    if name not in configs:
        raise ValueError(
            f"the fallback for {name} needs its config with a `_target_` in `model`."
        )
    file = f"{prefix}.pt"
    torch.save(module.state_dict(), path / file)
    return {
        "target": None,
        "config": configs[name],
        "fn": method,
        "wiring": call.wiring,
        "file": file,
    }


def assert_same_outputs(expected: Values, actual: Values) -> None:
    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-3,
        atol=1e-4,
        msg=lambda msg: f"exported pipeline gives different results: {msg}",
    )


@torch.no_grad()
def export_pipeline(
    module: BaseLightningModule,
    example: Values,
    path: str | Path,
    dynamic: Mapping[str, Iterable[int]] | None = None,
    fallback: Iterable[str] = (),
    configs: Mapping[str, Any] | None = None,
) -> None:
    """Write the inference pipeline of module to a new folder.

    example has one value for each input of the pipeline, with at least 2 samples.
    dynamic maps names of inputs, including those of networks inside samplers, to the
    dimensions that can change size. Defaults to the first one, the batch.

    fallback has names of nodes to save as weights instead of a graph. Those need the
    code of their model to run. configs has the hydra config of each module by name.
    """
    if not hasattr(torch.export.Dim, "DYNAMIC"):
        raise RuntimeError(f"export needs torch 2.6 or newer, not {torch.__version__}.")
    if "settings" in example:
        raise ValueError(
            "`settings` changes samplers of exported pipelines, rename that input."
        )
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"{path} is not empty.")
    module = module.cpu().eval()
    # start_step no longer matters after training
    used = [
        node
        for node in module.get_inference_pipeline().nodes
        if node.cond and not node.train_only
    ]
    if unknown := set(fallback) - {node.name for node in used}:
        raise ValueError(
            f"{sorted(unknown)} in fallback are not one of {[x.name for x in used]}."
        )
    exported = []
    outputs: Values = {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp, torch.random.fork_rng():
        tmp = Path(tmp)
        torch.manual_seed(0)
        for i, node in enumerate(used):
            name, call, prefix = node.name, node.call, f"{i}_{node.name}"
            described = {"name": name, "sampler": describe_sampler(node.sampler)}
            result, variants = record_node(call, node.sampler, example | outputs)
            outputs |= result
            if name in fallback:
                described |= export_weights(name, call, configs or {}, tmp, prefix)
            else:
                modules = module.pipeline_modules()
                described |= export_graphs(
                    name, call, modules, variants, dynamic or {}, tmp, prefix
                )
            exported.append(described)
        manifest = {
            "format": FORMAT_VERSION,
            "torch": torch.__version__,
            "nodes": exported,
        }
        (tmp / MANIFEST).write_text(json.dumps(manifest, indent=2), "utf8")
        torch.manual_seed(0)
        assert_same_outputs(outputs, load(tmp)(**example))
        shutil.copytree(tmp, path, dirs_exist_ok=True)
    logger.info(f"exported {[node['name'] for node in exported]} to {path}")


def get_model_configs(cfg: DictConfig) -> dict[str, Any]:
    model = (cfg.get("lightning_module") or {}).get("model") or cfg.get("model")
    if "_target_" in model:
        model = {MODEL_NAME: model}
    return {
        k: OmegaConf.to_container(v, resolve=True)
        for k, v in model.items()
        if OmegaConf.is_dict(v) and "_target_" in v
    }


def get_example(cfg: DictConfig, export_cfg: DictConfig) -> Values:
    if export_cfg.get("example") is not None:
        # torch functions do not accept the list type of omegaconf
        return instantiate(export_cfg.example, _convert_="all")
    datamodule: Any = build_data(cfg)
    loader = datamodule.val_dataloader()
    batch = None if loader is None else next(iter(loader), None)
    if batch is None:
        raise ValueError(
            "export needs inputs to trace the model with, but there is no validation data. "
            "Set `export.example` to a value for each input, or `val` in `data`."
        )
    return {
        k: v[:2].cpu() if isinstance(v, torch.Tensor) else v for k, v in batch.items()
    }


def load_module(cfg: DictConfig, export_cfg: DictConfig) -> BaseLightningModule:
    """With the weights of last_ckpt, or the average of export.checkpoints."""
    decay, regular = export_cfg.get("decay"), export_cfg.get("regular_weights", False)
    paths = export_cfg.get("checkpoints") or cfg.get("last_ckpt")
    if paths is None:
        raise ValueError(
            "set last_ckpt to the checkpoint to export, or export.checkpoints to several."
        )
    paths = find_checkpoints(paths)
    if decay is not None and len(paths) == 1:
        raise ValueError(f"decay is for averaging, but there is only {paths[0]}.")
    OmegaConf.update(cfg, "last_ckpt", paths[0], force_add=True)
    try:
        module = load_pretrained_module(cfg, strict=True)
    except RuntimeError as error:
        if "state_dict" in str(error):
            add_note(
                error,
                f"The config does not match {paths[0]}. Use the same one as in training, "
                "including stage=... if it was trained in a stage.",
            )
        raise
    if len(paths) > 1 or regular:
        module.load_state_dict(average_checkpoints(paths, decay, regular))
    return module


@hydra_entry_point
def main(cfg: DictConfig):
    export_cfg = cfg.get("export") or OmegaConf.create()
    dynamic: Any = OmegaConf.to_container(
        export_cfg.get("dynamic") or OmegaConf.create()
    )
    export_pipeline(
        load_module(cfg, export_cfg),
        get_example(cfg, export_cfg),
        export_cfg.get("dir", "export"),
        dynamic,
        export_cfg.get("fallback") or (),
        get_model_configs(cfg),
    )


if __name__ == "__main__":
    main()
