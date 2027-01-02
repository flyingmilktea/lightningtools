"""`nodes` and `keep` in `data`, which run functions on each sample."""

from typing import Any

import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from lightningtools.binding import MissingInputError, WrongResultError
from lightningtools.cli import build_data
from lightningtools.data import DataModule, SkipSample, prepare

ROWS = [{"index": i} for i in range(4)]


def load(index):
    return {"x": torch.tensor([float(index)]), "size": 1}


def double(x):
    return {"x": x * 2}


def scale(x, factor):
    return {"x": x * factor}


def total(x, offset=None):
    return {"total": x.sum() if offset is None else x.sum() + offset}


def make_offset(x):
    return {"offset": x.sum() * 0 + 10}


def reject_second(index):
    assert index != 1
    return {}


def just_a_number(index):
    return index


def batches(*nodes, train=False, **options):
    config: dict[str, Any] = {"batch_size": 4, "shuffle": False} | options
    module: Any = DataModule(ROWS, ROWS, nodes=nodes, **config)
    return list(module.train_dataloader() if train else module.val_dataloader())


def test_nodes_run_in_order():
    (batch,) = batches({"fn": load}, {"fn": double}, {"fn": "test_data_nodes.total"})

    assert set(batch) == {"index", "x", "size", "total"}
    assert batch["total"].tolist() == [0, 2, 4, 6]


def test_keep_and_inputs_and_output():
    (batch,) = batches(
        {"fn": load},
        {"fn": torch.square, "inputs": {"input": "x"}, "output": "squared"},
        keep=["squared"],
    )

    assert list(batch) == ["squared"]
    assert batch["squared"].flatten().tolist() == [0, 1, 4, 9]


@pytest.mark.parametrize("train", [True, False])
def test_train_only(train):
    nodes = [{"fn": load}, {"fn": double, "train_only": True}]
    (batch,) = batches(*nodes, train=train)
    assert batch["x"].flatten().tolist() == ([0, 2, 4, 6] if train else [0, 1, 2, 3])


def test_partials_of_hydra_in_workers():
    """Those of hydra 1.4 cannot be sent there."""
    config = {"_target_": "test_data_nodes.scale", "_partial_": True, "factor": 3}
    nodes = [{"fn": load}, {"fn": instantiate(config)}]
    transform = instantiate(config | {"_target_": "test_data_nodes.scale_batch"})

    (batch,) = batches(*nodes, transform=transform, num_workers=1)

    assert batch["x"].flatten().tolist() == [0, 9, 18, 27]


def scale_batch(batch, factor):
    return batch | {"x": batch["x"] * factor}


def test_late_value_of_an_optional_argument():
    """It would be left out without notice."""
    nodes = [{"fn": load}, {"fn": total}, {"fn": make_offset}]
    with pytest.raises(
        WrongResultError, match="total can use `offset`, but .*make_off"
    ):
        batches(*nodes)

    (batch,) = batches(nodes[0], nodes[2], nodes[1])
    assert batch["total"].tolist() == [10, 11, 12, 13]
    nodes[1] = {"fn": total, "inputs": {"x": "x"}}
    (batch,) = batches(*nodes)
    assert batch["total"].tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("num_workers", [0, 1])
@pytest.mark.parametrize(
    ("nodes", "options", "error"),
    [
        ([{"fn": double}], {}, r"data node double needs \['x'\], but only \['index'\]"),
        ([{"fn": just_a_number}], {}, "data node just_a_number does not return a dict"),
        ([{"fn": load}], {"keep": ["y"]}, r"`keep` of data has \['y'\], but only"),
    ],
)
def test_mistakes_in_the_config_are_not_skipped(
    nodes, options, error, num_workers, messages
):
    with pytest.raises((MissingInputError, WrongResultError), match=error):
        batches(*nodes, num_workers=num_workers, **options)
    assert messages == []


def test_failing_sample_is_skipped_and_names_the_node(messages):
    (batch,) = batches({"fn": reject_second}, {"fn": load})

    assert batch["index"].tolist() == [0, 2, 3]
    assert "skipped sample 1" in messages[0]
    assert "in data node reject_second" in messages[0]


def test_samples_that_are_tuples():
    data: Any = [(torch.ones(1) * i, i) for i in range(4)]
    dataset = torch.utils.data.TensorDataset(torch.arange(4.0)[:, None])
    options: dict[str, Any] = {"nodes": [{"fn": double}], "batch_size": 4}

    module = DataModule([dataset], dataset, names=["x"], **options)
    (batch,) = module.val_dataloader()
    assert batch["x"].flatten().tolist() == [0, 2, 4, 6]

    with pytest.raises(WrongResultError, match="Name the values with `names`"):
        next(iter(DataModule([dataset], data, **options).val_dataloader()))
    with pytest.raises(WrongResultError, match="has 2 values|have 2 values"):
        next(iter(DataModule([dataset], data, names="x", **options).val_dataloader()))


def test_huggingface_dataset():
    datasets = pytest.importorskip("datasets")
    data = datasets.Dataset.from_dict({"index": [1, 2], "text": ["a", "b"]})
    options: dict[str, Any] = {
        "nodes": [{"fn": load}],
        "keep": ["x", "text"],
        "batch_size": 2,
    }

    (batch,) = DataModule(data, data, **options).val_dataloader()

    assert batch["x"].flatten().tolist() == [1, 2]
    assert batch["text"] == ["a", "b"]
    streaming = DataModule(data.to_iterable_dataset(), **options)
    with pytest.raises(ValueError, match="nodes and keep do not work with streaming"):
        streaming.train_dataloader()


def test_lists_of_rows_and_of_training_phases():
    assert DataModule(ROWS).train_datasets == [ROWS]
    assert DataModule([ROWS, ROWS]).train_datasets == [ROWS, ROWS]


@pytest.mark.parametrize(
    ("node", "error"),
    [
        ("test_data_nodes.load", r"is a dict such as \{fn: test_data_nodes.load\}"),
        ({"output": "x"}, "needs `fn`"),
        ({"fn": load, "trainonly": True}, "did you mean `train_only`"),
        ({"fn": load, "freeze": True}, "data node .* has no option `freeze`"),
    ],
)
def test_wrong_nodes_are_explained(node, error):
    with pytest.raises(ValueError, match=error):
        DataModule(ROWS, nodes=[node])


def skip_odd(index):
    if index % 2:
        raise SkipSample("odd")
    return {}


def not_for_odd(index):
    assert index % 2 == 0
    return {}


def test_nodes_can_skip_samples():
    """Those after it do not run."""
    (batch,) = batches({"fn": skip_odd}, {"fn": not_for_odd}, skip_errors=0)
    assert batch["index"].tolist() == [0, 2]


def list_rows(name, count):
    return [{name: i} for i in range(count)]


def load_other(number):
    if number == 1:
        raise SkipSample("odd")
    return {"x": torch.tensor([number + 10.0])}


def mixed_config(**options):
    def entry(name, count, fn):
        return {
            "_target_": "lightningtools.data.prepare",
            "dataset": {
                "_target_": "test_data_nodes.list_rows",
                "name": name,
                "count": count,
            },
            "nodes": [{"fn": f"test_data_nodes.{fn}"}],
            "keep": ["x"],
        }

    datasets = [entry("index", 2, "load"), entry("number", 3, "load_other")]
    mixed = {"_target_": "torch.utils.data.ConcatDataset", "datasets": datasets}
    return OmegaConf.create({"data": {"train": mixed, "val": mixed} | options})


@pytest.mark.parametrize("num_workers", [0, 2])
def test_datasets_with_their_own_nodes(num_workers):
    cfg = mixed_config(
        nodes=[{"fn": "test_data_nodes.double"}], batch_size=5, num_workers=num_workers
    )
    (batch,) = build_data(cfg).val_dataloader()

    assert list(batch) == ["x"]
    assert batch["x"].flatten().tolist() == [0, 2, 20, 24]


def test_prepare_with_names():
    dataset = prepare([(1, 2)], [{"fn": load}], keep="size", names=["index", "label"])
    assert dataset[0] == {"size": 1}


def test_prepare_where_it_does_not_work():
    with pytest.raises(ValueError, match="train_only does not work in `prepare`"):
        prepare(ROWS, [{"fn": load, "train_only": True}])
    with pytest.raises(ValueError, match=r"prepare does not work with .* DataLoader"):
        prepare(torch.utils.data.DataLoader(ROWS), [{"fn": load}])  # ty: ignore
