from pathlib import Path

import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from lightningtools.cli import register_resolvers

EXAMPLE = Path(__file__).parent.parent / "examples" / "mnist"


def test_mnist_model_trains_on_one_batch(monkeypatch):
    """Without the dataset, which needs a download."""
    pytest.importorskip("datasets", reason="needs the examples dependency group")
    monkeypatch.syspath_prepend(EXAMPLE)
    register_resolvers()
    cfg = OmegaConf.load(EXAMPLE / "configs" / "config.yaml")
    module = instantiate(cfg.lightning_module)
    batch = {
        "image": torch.rand(4, 1, 28, 28),
        "label": torch.tensor([3, 1, 4, 1]),
    }

    losses = []
    optimizer = module.configure_optimizers()[0]["optimizer"]
    for _ in range(20):
        outputs = module(batch)
        loss = module.losses["main"](**(batch | outputs))["ce"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    assert outputs["logits"].shape == (4, 10)
    assert losses[-1] < losses[0]
