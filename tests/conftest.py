import inspect
import os
from pathlib import Path
from typing import Any

import lightning as L
import pytest
import torch
from hydra import compose, initialize_config_dir
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import Logger
from lightning.pytorch.utilities.model_summary import ModelSummary
from loguru import logger

from lightningtools import reporter
from lightningtools.cli import adapt_overrides
from lightningtools.trainer import BaseLightningModule

needs_export = pytest.mark.skipif(
    not hasattr(torch.export.Dim, "DYNAMIC"), reason="export needs torch 2.6"
)
needs_cache_export = pytest.mark.skipif(
    torch.__version__ < "2.10", reason="export with a cache needs torch 2.10"
)
needs_save_on_exception = pytest.mark.skipif(
    "save_on_exception" not in inspect.signature(ModelCheckpoint).parameters,
    reason="needs lightning 2.5.3",
)
needs_flops = pytest.mark.skipif(
    not hasattr(ModelSummary, "total_flops"),
    reason="lightning is too old to count FLOPs",
)

ROOT = Path(__file__).parent.parent
# configs of both can use the python files of both
PROJECTS = [ROOT / "examples" / "recipes", ROOT / "tests" / "project"]


def find_project(config_name):
    """The folder that has this config."""
    for project in PROJECTS:
        if (project / "configs" / f"{config_name}.yaml").exists():
            return project
    raise FileNotFoundError(config_name)


def project_env():
    return os.environ | {"PYTHONPATH": os.pathsep.join(map(str, PROJECTS))}


class RecordingLogger(Logger):
    """Stands in for WandbLogger, keeps everything logged in memory."""

    name = "recording"
    version = "0"

    def __init__(self):
        super().__init__()
        self.media = []
        self.metrics = []

    @property
    def experiment(self):
        return self

    def log(self, data, step=None, commit=None):
        self.media.extend((step, name) for name in data)

    def log_metrics(self, metrics, step=None):
        self.metrics.append((step, metrics))

    def log_hyperparams(self, params, *args, **kwargs):
        pass

    @property
    def media_names(self):
        return {name for _, name in self.media}


class ToyModule(BaseLightningModule):
    """One linear layer, pipeline and optimizer for each name."""

    def __init__(
        self,
        names=("g",),
        activation=None,
        detach=(),
        lr=0.01,
        configure_schedulers=None,
    ):
        def build(name):
            layer = torch.nn.Linear(4, 1)

            def forward(x):
                reporter.report(f"direct_{name}", 1, tag="media")
                reporter.delayed_report(f"delayed_{name}", tag="media", value=1)
                y = layer(x)
                if activation is not None:
                    y = activation(y)
                return {f"y_{name}": y.detach() if name in detach else y}

            return {"modules": {name: layer}, "methods": {"forward": forward}}

        def make_loss(name):
            return lambda **kwargs: kwargs[f"y_{name}"] ** 2

        super().__init__(
            {name: build(name) for name in names},
            inference=[{"module": names[0]}],
            optimizers={
                name: {
                    "params": [name],
                    "pipeline": [{"module": name}],
                    "loss": {f"l_{name}": make_loss(name)},
                }
                for name in names
            },
        )
        self.names = names
        self.lr = lr
        self.activation = activation
        self.configure_schedulers = configure_schedulers

    def configure_optimizers(self):
        optimizers = [
            torch.optim.SGD(getattr(self, name).parameters(), lr=self.lr)
            for name in self.names
        ]
        if self.configure_schedulers is None:
            return optimizers
        return optimizers, self.configure_schedulers(optimizers)


class ToyDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 40

    def __getitem__(self, index):
        return {"x": torch.full((4,), index / 40)}


@pytest.fixture(autouse=True)
def clean_reporter():
    """Registered functions and warnings last for the whole process."""
    reporter.__init__()
    reporter.register("media", lambda *args, **kwargs: "media")
    yield
    assert reporter.active is None
    reporter.__init__()


@pytest.fixture
def fit(tmp_path):
    """Run 20 training batches per epoch, optionally followed by validation."""

    def _fit(
        module,
        val=False,
        datamodule=None,
        loader=None,
        ckpt_path=None,
        callbacks=(),
        **trainer_kwargs,
    ):
        config: dict[str, Any] = {
            "accelerator": "cpu",
            "max_epochs": 1,
            "logger": RecordingLogger(),
            "log_every_n_steps": 10,
            "num_sanity_val_steps": 0,
            "enable_checkpointing": False,
            "enable_progress_bar": False,
            "default_root_dir": tmp_path,
        }
        trainer: Any = L.Trainer(**(config | trainer_kwargs))
        trainer.callbacks.extend(callbacks)
        if datamodule is not None:
            trainer.fit(module, datamodule=datamodule, ckpt_path=ckpt_path)
            return trainer
        if loader is None:
            loader = torch.utils.data.DataLoader(ToyDataset(), batch_size=2)
        trainer.fit(module, loader, loader if val else None, ckpt_path=ckpt_path)
        return trainer

    return _fit


@pytest.fixture
def load_config(monkeypatch):
    for project in PROJECTS:
        monkeypatch.syspath_prepend(project)

    def _load_config(name, *overrides):
        path = str(find_project(name) / "configs")
        with initialize_config_dir(path, version_base="1.3"):
            return compose(name, adapt_overrides(overrides))

    return _load_config


@pytest.fixture
def messages():
    messages = []
    handler = logger.add(messages.append, format="{message}")
    yield messages
    logger.remove(handler)
