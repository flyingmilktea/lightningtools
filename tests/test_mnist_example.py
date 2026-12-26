from pathlib import Path
from typing import Any

import torch
from hydra.utils import get_object
from omegaconf import OmegaConf

from lightningtools.loading import build_module

EXAMPLE = Path(__file__).parent.parent / "examples" / "mnist"


def test_mnist_model_trains_on_one_batch(monkeypatch):
    """Without the dataset, which needs a download."""
    monkeypatch.syspath_prepend(EXAMPLE)
    cfg: Any = OmegaConf.load(EXAMPLE / "configs" / "config.yaml")
    module: Any = build_module(cfg)
    batch = {
        "image": torch.randint(256, (4, 1, 28, 28), dtype=torch.uint8),
        "label": torch.tensor([3, 1, 4, 1]),
    }

    batch = get_object(cfg.data.transform)(batch)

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
    assert 0 <= module.metrics(**(batch | outputs))["accuracy"] <= 1
