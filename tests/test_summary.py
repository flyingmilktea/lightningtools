"""The summary of what is going to run, printed before training."""

import textwrap
from typing import Any

import pytest
import torch
from conftest import ToyModule
from loguru import logger
from rich.console import Console

from lightningtools.cli import build_data
from lightningtools.loading import build_module
from lightningtools.summary import describe_export, describe_run, make_table
from lightningtools.trainer import BaseLightningModule


@pytest.fixture
def summarize(fit, load_config):
    def _summarize(name, *overrides):
        cfg = load_config(name, *overrides)
        module: Any = build_module(cfg)
        trainer = fit(module, datamodule=build_data(cfg), max_epochs=0)
        rows = describe_run(module, trainer)
        width = max(len(title.strip()) for title, _ in rows)
        return "\n".join(
            f"{title.strip() if i == 0 else '':<{width}}  {line}"
            for title, lines in rows
            for i, line in enumerate(lines or ["none"])
        )

    return _summarize


def test_one_optimizer(summarize):
    summary = summarize(
        "scheduler",
        "+loss.penalty={fn: models.generator_loss, inputs: {score_fake: logits}, scale: 0.1}",
        "+loss.extra={fn: models.generator_loss, inputs: {score_fake: logits}, val_only: true}",
        "+trainer.gradient_clip_val=1",
    )

    assert summary == textwrap.dedent(
        """\
        train      model(x=image) → logits
        loss       ce: cross_entropy(input=logits, target=label)
                   penalty: generator_loss(score_fake=logits) × 0.1
                   extra: generator_loss(score_fake=logits)  (validation only)
        metrics    accuracy(logits, label)
        optimizer  AdamW, lr 0.05
        scheduler  NoamLR, updated every step
        clipping   gradient norm 1
        export     model"""
    )


def test_several_optimizers(summarize):
    summary = summarize("gan", "+optimizers.d.repeat=2", "+same_batch=false")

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
        "flow_matching",
        "pipeline=[{fn: toy.shift, train_only: true}, {fn: models.add_noise}, "
        "{module: velocity, output: velocity}]",
    )

    assert "shift(image)  (train only)\n" in summary
    assert summary.endswith("velocity with euler")


@pytest.mark.parametrize("enabled", [True, False])
def test_table_is_printed(fit, capsys, enabled):
    fit(ToyModule(), max_epochs=0, enable_model_summary=enabled)

    output = capsys.readouterr().out
    assert ("│ optimizer │ SGD, lr 0.01" in output) == enabled


def test_names_in_brackets_are_not_styles():
    console = Console(width=80)
    with console.capture() as capture:
        console.print(make_table([("loss", ["f(x=[bold]a)"]), ("metrics", [])]))

    assert "│ loss    │ f(x=[bold]a) │" in capture.get()
    assert "│ metrics │ none         │" in capture.get()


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


class OwnSampler:
    def __call__(self, network, noise):
        return network(x=noise)


def test_sampler_that_cannot_be_exported():
    messages: list[Any] = []
    handler = logger.add(messages.append, format="{message}")
    try:
        module: Any = BaseLightningModule(
            torch.nn.Linear(4, 4),
            inputs={"input": "x"},
            sampler=OwnSampler(),
            loss={"l": lambda sample: sample.sum()},
            optimizer=torch.optim.SGD,
        )
    finally:
        logger.remove(handler)

    assert "model can be trained but not exported" in "".join(messages)
    text = describe_export(module.inference_pipeline)
    assert text == "model with OwnSampler  (not possible with OwnSampler)"
