import csv
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).parent.parent / "examples" / "image_classifier"

# runs without access to the example or its config
SERVE = """
import sys
import torch
from lightningtools.runtime import load

images = torch.randn(5, 1, 8, 8) * 0.1
images[:, :, :4, 4:] += 2
print(load(sys.argv[1])(image=images)["logits"].argmax(-1).tolist())
training = {"lightning", "ray", "hydra", "omegaconf", "munch", "wandb", "loguru"}
print(sorted(training & set(sys.modules)))
"""


def run(*args, cwd):
    result = subprocess.run(
        [sys.executable, *args],
        check=False,
        cwd=cwd,
        timeout=120,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    return result.stdout


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    path = tmp_path_factory.mktemp("train")
    run(
        "-m",
        "lightningtools.trainer",
        f"hydra.run.dir={path}",
        "+trainer.accelerator=cpu",
        cwd=EXAMPLE,
    )
    return path


def test_training_learns(trained):
    (metrics,) = trained.rglob("metrics.csv")
    with open(metrics, encoding="utf8") as file:
        losses = [float(r["valid/ce"]) for r in csv.DictReader(file) if r["valid/ce"]]
    assert len(losses) == 3
    # random guessing gives log(4) = 1.39
    assert losses[-1] < 0.3


def test_export_runs_with_only_torch(trained, tmp_path):
    (ckpt,) = trained.rglob("*.ckpt")
    # hydra needs = in values to be escaped
    escaped = str(ckpt).replace("=", "\\=")
    run(
        "-m",
        "lightningtools.export",
        f"last_ckpt={escaped}",
        f"export.dir={tmp_path / 'deploy'}",
        f"hydra.run.dir={tmp_path / 'hydra'}",
        cwd=EXAMPLE,
    )

    predictions, training_modules = run(
        "-c", SERVE, str(tmp_path / "deploy"), cwd=tmp_path
    ).splitlines()

    # the top right quadrant is brighter
    assert predictions == "[1, 1, 1, 1, 1]"
    assert training_modules == "[]"
