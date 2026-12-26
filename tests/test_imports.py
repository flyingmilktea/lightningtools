import subprocess
import sys

import pytest

# importing any of these must not start or change other libraries
CHECK = """
import logging, os, sys
import {module}
assert "ray" not in sys.modules
assert "HYDRA_MAIN_MODULE" not in os.environ
print(sorted({training} & set(sys.modules)))
"""
TRAINING = {"lightning", "ray", "hydra", "omegaconf", "munch", "wandb", "loguru"}


def modules_loaded_by(module):
    return subprocess.run(
        [sys.executable, "-c", CHECK.format(module=module, training=TRAINING)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_trainer_import_has_no_side_effects():
    modules_loaded_by("lightningtools.trainer")


@pytest.mark.parametrize(
    "module",
    ["lightningtools.runtime", "lightningtools.samplers", "lightningtools._reporter"],
)
def test_deployment_does_not_need_training_libraries(module):
    assert modules_loaded_by(module) == "[]"
