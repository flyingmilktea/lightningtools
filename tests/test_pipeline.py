from functools import partial

import pytest
import torch

from lightningtools.binding import BoundCall, MissingInputError
from lightningtools.pipeline import (
    Loss,
    LossSet,
    MetricSet,
    Node,
    Pipeline,
    check_batch,
)


def node(fn, name="step", inputs=None, output=None, **options):
    return Node(BoundCall(name, fn, inputs, output), **options)


def test_partial_keeps_later_arguments():
    def fn(a, b, *, c=0):
        return a + b + c

    assert BoundCall("fn", partial(fn, a=1), output="y")(b=2, c=3) == {"y": 6}


def test_inputs_can_name_only_some_arguments():
    def fn(a, b, optional=0):
        return a + b + optional

    call = BoundCall("fn", fn, {"a": "x"}, "y")

    # an optional argument is only used by accident here, so it is left out
    assert call(x=1, b=2, optional=100) == {"y": 3}
    with pytest.raises(MissingInputError, match=r"needs \['b'\]"):
        call(x=1)


def test_augmentation_overwrites_without_warning(messages):
    pipeline = Pipeline([node(lambda image: {"image": image * 2})])

    assert pipeline(image=1) == {"image": 2}
    assert messages == []


def test_accidental_overwrite_warns_once(messages):
    def decoder(z):
        return {"mel": z}

    for _ in range(2):
        pipeline = Pipeline([node(decoder, "decoder")])
        pipeline(z=1, mel=2)
        pipeline(z=1, mel=2)

    assert [m for m in messages if m.startswith("decoder replaces `mel`")] == messages
    assert len(messages) == 2

    Pipeline([node(decoder, overwrite=True)])(z=1, mel=2)
    assert len(messages) == 2


def test_missing_input_mentions_skipped_steps():
    pipeline = Pipeline(
        [
            node(lambda x: {"z": x}, "encoder", start_step=100),
            node(lambda z: {"y": z}, "decoder"),
        ]
    )

    assert pipeline(x=1, step=100) == {"z": 1, "y": 1}
    with pytest.raises(
        MissingInputError, match="decoder needs .*encoder is skipped until step 100"
    ):
        pipeline(x=1, step=99)


def test_loss_mentions_skipped_steps():
    losses = LossSet([Loss(BoundCall("loss l", lambda y: y, default_output="l"))])
    encoder = Node(BoundCall("encoder", lambda x: x, output="y"))
    other = Node(BoundCall("other", lambda x: x, output="z"))
    reason = "is disabled by cond"

    with pytest.raises(MissingInputError, match="Note that encoder is disabled") as e:
        losses(x=1, skipped=[(encoder, reason), (other, reason)])
    assert "other" not in str(e.value)  # its output is not what is missing


def test_losses_do_not_replace_data(messages):
    losses = [
        Loss(BoundCall("loss mel", lambda mel: mel * 2, default_output="mel")),
        Loss(BoundCall("loss other", lambda mel: mel, default_output="other")),
    ]

    assert LossSet(losses)(mel=1) == {"mel": 2, "other": 1}
    assert messages == []


def test_loss_can_start_later():
    losses = LossSet([Loss(BoundCall("l", lambda x: x, default_output="l"), 2, 10)])

    assert losses(x=1, step=9) == {}
    assert losses(x=1, step=10) == {"l": 2}


def test_freeze_and_step_as_input():
    layer = torch.nn.Linear(1, 1)
    pipeline = Pipeline([node(lambda x, step: {"y": layer(x), "s": step}, freeze=True)])

    outputs = pipeline(x=torch.ones(1, 1), step=3)

    assert not outputs["y"].requires_grad
    assert outputs["s"] == 3


def test_reserved_names_in_batch_are_rejected():
    with pytest.raises(ValueError, match=r"\['step'\] in the batch are reserved"):
        check_batch({"step": 1, "x": 2})


def test_keyword_only_arguments_are_bound():
    def fn(a, *, b=1):
        return a + b

    assert BoundCall("fn", fn, output="sum")(a=1, b=5, unused=0) == {"sum": 6}


def test_metrics_do_not_see_each_other():
    metrics = MetricSet(
        [
            BoundCall("metric x", lambda x: x + 1, default_output="x"),
            BoundCall("metric y", lambda x: x + 1, default_output="y"),
        ]
    )
    assert metrics(x=1) == {"x": 2, "y": 2}


def test_metric_with_missing_input_is_named():
    metrics = MetricSet([BoundCall("metric m", lambda y: y, default_output="m")])
    with pytest.raises(KeyError, match="metric m needs .*'y'"):
        metrics(x=1)


def test_misspelled_input_is_suggested():
    """Instead of blaming nodes that were skipped."""
    pipeline = Pipeline(
        [
            Node(BoundCall("augment", lambda x: {"x": x}), train_only=True),
            Node(BoundCall("loss", lambda label: {"y": label})),
        ]
    )

    with pytest.raises(MissingInputError, match=r"mean \['labels'\]\?$"):
        pipeline(x=1, labels=2)


def test_unknown_argument_in_inputs():
    with pytest.raises(ValueError, match="does not take `inputs`.* mean `input`"):
        BoundCall("ce", torch.nn.functional.cross_entropy, {"inputs": "logits"})

    BoundCall("any", lambda **kwargs: kwargs, {"inputs": "logits"})


def test_output_of_a_function_that_already_names_it():
    with pytest.raises(ValueError, match="augment already returns a dict with `x`"):
        BoundCall("augment", lambda x: {"x": x}, output="x")(x=1)

    # a dict can still be passed on as one value
    call = BoundCall("encoder", lambda x: {"hidden": x}, output="features")
    assert call(x=1) == {"features": {"hidden": 1}}


def test_unused_input_of_sampler_is_reported_once(messages):
    def sample(network, x, mask=None, steps=1):
        assert mask is None
        return network(x=x)

    sampled = node(lambda x: x, output="y", sampler=partial(sample, steps=2))
    pipeline = Pipeline([sampled])
    for _ in range(2):
        pipeline(x=1, mask=2, steps=3)

    assert len(messages) == 1
    assert "does not get `mask` of the batch" in messages[0]


def scaled(x, factor=1, **others):
    return {"y": x * factor, "others": sorted(others)}


def test_preset_arguments_are_not_replaced_by_values():
    preset = partial(partial(scaled, factor=2))
    assert BoundCall("fn", preset)(x=1, factor=100, z=0) == {"y": 2, "others": ["z"]}
    assert not BoundCall("fn", partial(torch.add, alpha=2), {"input": "x"}).reads(
        "alpha"
    )
    # unless the config asks for it
    call = BoundCall("fn", preset, inputs={"x": "x", "factor": "f"})
    assert call(x=1, f=3)["y"] == 3
