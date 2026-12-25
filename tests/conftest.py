from typing import Any

import lightning as L
import munch
import pytest
import torch
from lightning.pytorch.loggers import Logger

from lightningtools import reporter
from lightningtools.trainer import BaseLightningModule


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
        train_stage="default",
        activation=None,
        detach=(),
        lr=0.01,
        configure_schedulers=None,
    ):
        def make_method(name, layer):
            def method(x):
                reporter.report(f"direct_{name}", 1, tag="media")
                reporter.delayed_report(f"delayed_{name}", tag="media", value=1)
                y = layer(x)
                if activation is not None:
                    y = activation(y)
                return {f"y_{name}": y.detach() if name in detach else y}

            return method

        def make_loss(name):
            return lambda **kwargs: {f"l_{name}": kwargs[f"y_{name}"] ** 2}

        layers = {name: torch.nn.Linear(4, 1) for name in names}
        model = {
            "modules": {
                name: {
                    "modules": {name: layer},
                    "methods": {"run": make_method(name, layer)},
                }
                for name, layer in layers.items()
            },
            "pipelines": {
                train_stage: {name: [{"module": name, "fn": "run"}] for name in names}
            },
            "inference_pipeline": [{"module": names[0], "fn": "run"}],
        }
        lossfuncs = {
            "loss_functions": {name: {"loss_fn": make_loss(name)} for name in names},
            "loss_sets": {
                train_stage: {name: [name] for name in names} | {"val": [names[0]]}
            },
        }
        model_cfg = munch.munchify(model)
        loss_cfg = munch.munchify(lossfuncs)
        super().__init__(
            model_cfg,
            loss_cfg,
            optimizer_order=list(names),
            train_stage=train_stage,
        )
        self.model_cfg = model_cfg
        self.loss_cfg = loss_cfg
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
        loader = torch.utils.data.DataLoader(ToyDataset(), batch_size=2)
        trainer.fit(module, loader, loader if val else None, ckpt_path=ckpt_path)
        return trainer

    return _fit
