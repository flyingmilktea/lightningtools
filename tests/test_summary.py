"""The summary of what is going to run, printed before training."""

import textwrap
from pathlib import Path
from typing import Any

import pytest
from conftest import ToyModule
from hydra import compose, initialize_config_dir
from loguru import logger

from lightningtools.cli import adapt_overrides, build_data
from lightningtools.loading import build_module
from lightningtools.summary import describe_run

PROJECT = Path(__file__).parent / "project"


@pytest.fixture
def summarize(fit, monkeypatch):
    monkeypatch.syspath_prepend(PROJECT)

    def _summarize(name, *overrides, **options):
        with initialize_config_dir(str(PROJECT / "configs"), version_base="1.3"):
            cfg = compose(name, adapt_overrides(overrides))
        messages: list[Any] = []
        handler = logger.add(messages.append, format="{message}")
        fit(build_module(cfg), datamodule=build_data(cfg), max_epochs=0, **options)
        logger.remove(handler)
        return "".join(messages).strip()

    return _summarize


def test_one_optimizer(summarize):
    summary = summarize(
        "scheduler",
        "+loss.penalty={fn: toy.generator_loss, inputs: {score_fake: logits}, scale: 0.1}",
        "+trainer.gradient_clip_val=1",
    )

    assert summary == textwrap.dedent(
        """\
        train      model(x=image) → logits
        loss       ce: cross_entropy(input=logits, target=label)
                   penalty: generator_loss(score_fake=logits) × 0.1
        metrics    accuracy(logits, label)
        optimizer  AdamW, lr 0.05
        scheduler  NoamLR, updated every step
        clipping   gradient norm 1
        export     model"""
    )


def test_several_optimizers(summarize):
    summary = summarize("gan", "+optimizers.d.repeat=2")

    assert summary == textwrap.dedent(
        """\
        train g      generator(x=noise) → fake
                     discriminator(x=fake) → score_fake
        loss g       adv: generator_loss(score_fake)
        train d      generator(x=noise) → fake  (frozen)
                     discriminator(x=fake) → score_fake
                     discriminator(x=image) → score_real
        loss d       adv: discriminator_loss(score_fake, score_real)
        turns        g, d, d, one batch each
        metrics      none
        optimizer g  AdamW, lr 0.05
        scheduler g  none
        optimizer d  AdamW, lr 0.05
        scheduler d  none
        clipping     none
        export       generator"""
    )


def test_sampler_and_train_only_node(summarize):
    summary = summarize(
        "flow",
        "pipeline=[{fn: toy.shift, train_only: true}, {fn: toy.add_noise}, "
        "{module: velocity, output: velocity}]",
    )

    assert "shift(image)  (train only)\n" in summary
    assert summary.endswith("velocity with euler")


def test_off_without_model_summary(summarize):
    assert summarize("classifier", enable_model_summary=False) == ""


def test_replaced_parts_of_a_subclass(fit):
    module: Any = ToyModule(("g", "d"))

    def own_loss(**values):
        return {"l": values["y_g"].mean()}

    module.losses["g"] = own_loss
    module.metrics = None
    trainer = fit(module, max_epochs=0)

    rows = dict(describe_run(module, trainer))
    assert rows["loss g"] == ["own_loss"]
    assert rows["metrics"] == []
