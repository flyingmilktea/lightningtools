from typing import Any

import lightning as L
import pytest
import torch
import wandb
from conftest import RecordingLogger, ToyDataset, ToyModule
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from loguru import logger

from lightningtools import ReporterCallback, WandbWriter, Writer, reporter


def test_delayed_media_is_logged(fit):
    trainer = fit(ToyModule(), val=True)

    names = [name for _, name in trainer.logger.media]
    # 20 steps with log_every_n_steps=10, and only the first validation batch
    assert names.count("delayed_g") == 2
    assert names.count("valid/delayed_g") == 1


def test_media_is_logged_for_every_optimizer(fit):
    trainer = fit(ToyModule(("g", "d")))

    names = [name for _, name in trainer.logger.media]
    for name in ("direct_g", "direct_d", "delayed_g", "delayed_d"):
        assert names.count(name) == 2, name


def test_register_dict():
    reporter.register_dict({"audio": str, "image": repr})

    assert reporter.write_fns["audio"] is str
    assert reporter.write_fns["image"] is repr


class PlainLightningModule(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(4, 1)

    def training_step(self, batch, batch_idx):
        loss = (self.layer(batch["x"]) ** 2).mean()
        reporter.report("loss", loss)
        reporter.report("direct", tag="media", value=1)
        reporter.delayed_report("delayed", tag="media", value=1)
        return loss

    def test_step(self, batch, batch_idx):
        reporter.report("test_loss", (self.layer(batch["x"]) ** 2).mean())
        reporter.report("direct", tag="media", value=1)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


def test_reporter_works_with_any_lightning_module(fit):
    trainer = fit(PlainLightningModule(), callbacks=[ReporterCallback()])

    names = [name for _, name in trainer.logger.media]
    assert names.count("direct") == 2
    assert names.count("delayed") == 2
    assert "loss" in trainer.callback_metrics


def make_trainer(**kwargs) -> Any:
    config: dict[str, Any] = {
        "accelerator": "cpu",
        "logger": RecordingLogger(),
        "enable_progress_bar": False,
        "enable_checkpointing": False,
    }
    return L.Trainer(**(config | kwargs))


def make_loader():
    return torch.utils.data.DataLoader(ToyDataset(), batch_size=2)


def test_validate_reports_without_fit():
    trainer = make_trainer()

    trainer.validate(ToyModule(), make_loader(), verbose=False)

    assert "valid/loss" in trainer.callback_metrics
    assert [name for _, name in trainer.logger.media].count("valid/direct_g") == 1


def test_test_loop_reports():
    trainer = make_trainer(callbacks=[ReporterCallback()])

    trainer.test(PlainLightningModule(), make_loader(), verbose=False)

    assert "test_loss" in trainer.callback_metrics
    assert [name for _, name in trainer.logger.media] == ["test/direct"]


def test_run_ends_when_training_fails(fit):
    module: Any = ToyModule()

    def fail(*args):
        raise RuntimeError("failed")

    module.training_step = fail
    with pytest.raises(RuntimeError, match="failed"):
        fit(module)

    assert reporter.active is None


def test_logger_without_media_warns_once(fit, tmp_path):
    messages = []
    handler = logger.add(messages.append, format="{message}")

    fit(ToyModule(), logger=CSVLogger(tmp_path))
    logger.remove(handler)

    assert sum("no logger supports media" in message for message in messages) == 1


def test_missing_callback_warns_once(fit):
    with pytest.warns(UserWarning, match="ReporterCallback") as warnings:
        fit(PlainLightningModule())

    assert sum("ReporterCallback" in str(w.message) for w in warnings) == 1


def test_reporter_is_not_a_callback_anymore():
    # before lightning 2.5, it fails earlier with a message of its own
    message = "ReporterCallback|Expected a parent"
    with pytest.raises((AttributeError, ValueError), match=message):
        make_trainer(callbacks=[reporter]).fit(ToyModule(), make_loader())


class RecordingWriter(Writer):
    def __init__(self):
        self.scalars = []
        self.media = []

    def write_scalars(self, values, step, **options):
        self.scalars.append((step, values))

    def write_media(self, name, value, step):
        self.media.append((step, name, value))


def test_plain_pytorch_loop():
    writer = RecordingWriter()
    reporter.register("sum", lambda values: sum(values))

    with reporter.run(writer, log_every=2) as run:
        for step in range(4):
            run.set_step(step)
            reporter.report("loss", torch.tensor(float(step)))
            for value in (1, 2):
                reporter.delayed_report(
                    "total",
                    tag="sum",
                    values=[value],
                    reducer={"values": lambda old, new: old + new},
                )
        for value in (1.0, 3.0):
            run.set_step(step, split="valid")
            reporter.report("loss", value)
            reporter.report("total", tag="sum", values=[value])
    reporter.report("loss", 0)

    assert writer.scalars == [
        (0, {"loss": 0.0}),
        (2, {"loss": 2.0}),
        (3, {"valid/loss": 2.0}),
    ]
    assert writer.media == [(0, "total", 3), (2, "total", 3), (3, "valid/total", 1.0)]


def test_media_without_registered_function_is_explained():
    with reporter.run(RecordingWriter()) as run:
        run.set_step(0)
        with pytest.raises(ValueError, match="register a function for tag 'audio'"):
            reporter.report("sample", tag="audio", wav=1)


def test_pause():
    writer = RecordingWriter()
    with reporter.run(writer, log_every=1) as run:
        run.set_step(0)
        with reporter.pause():
            reporter.report("loss", 1)

    assert writer.scalars == []


def test_media_is_kept_when_wandb_is_ahead():
    """wandb drops values for steps before its own."""

    class Experiment:
        step = 10

        def __init__(self):
            self.steps = []

        def log(self, values, step=None, commit=True):
            self.steps.append(step)

    run: Any = Experiment()
    writer = WandbWriter(run)
    writer.write_media("image", 1, step=5)
    writer.write_media("image", 1, step=10)
    writer.write_media("image", 1, step=20)

    assert run.steps == [None, 10, 20]


def test_media_reaches_wandb_when_logging_every_step(fit, tmp_path, monkeypatch, capfd):
    monkeypatch.setenv("WANDB_MODE", "offline")
    reporter.register("media", lambda value: wandb.Html(str(value)))

    module = ToyModule()
    # wandb is ahead of the training step after the first validation
    options = {"max_epochs": 2, "log_every_n_steps": 1}
    fit(module, val=True, logger=WandbLogger(save_dir=tmp_path), **options)
    assert wandb.run is not None
    wandb.finish()

    output = "".join(capfd.readouterr())
    assert "Run summary" in output
    assert "less than" not in output


def test_values_of_training_and_validation_have_different_names(fit):
    class ReportingModule(ToyModule):
        def compute_loss(self, *args, **kwargs):
            reporter.report("value", 1.0)
            reporter.report("valid/own", 1.0)
            reporter.report("valid_frames", 1.0)
            reporter.report("attention/entropy", 1.0)
            reporter.report("val_own", 1.0)
            reporter.report("own", tag="media", value=1)
            return super().compute_loss(*args, **kwargs)

    trainer = fit(ReportingModule(), val=True)

    names = set(trainer.callback_metrics)
    assert {"value", "valid/value", "valid/own", "valid/loss", "val_own"} <= names
    assert {"valid_frames", "valid/valid_frames"} <= names
    assert {"attention/entropy", "valid_attention/entropy"} <= names
    assert all(name.count("/") <= 1 for name in names)
    assert {"own", "valid/own"} <= trainer.logger.media_names
