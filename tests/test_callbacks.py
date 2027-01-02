from types import SimpleNamespace
from typing import Any

import pytest
import torch
from conftest import ToyModule

from lightningtools.callbacks import OutlierDetector, WarmerScheduler


def test_outlier_detector_ignores_skipped_steps(fit, tmp_path):
    module: Any = ToyModule()
    # an empty loss set makes training_step and validation_step return None
    module.losses = {"g": lambda **kwargs: {}}
    detector = OutlierDetector(tmp_path / "outliers", log_key="x")

    trainer = fit(module, val=True, callbacks=[detector])

    assert trainer.global_step == 0
    assert not detector.outlier_logs


def test_outlier_detector_keeps_statistics_on_resume(fit, tmp_path):
    def make_detector() -> Any:
        return OutlierDetector(tmp_path / "outliers", log_key="x", start_step=0)

    detector = make_detector()
    for _ in range(100):
        detector.update_stats("l", torch.tensor([9.0, 10.0, 11.0]))
    detector.outlier_logs["l"]["song"] = {"name": "song", "outlier_score": 1.0}
    fit(ToyModule(), callbacks=[detector]).save_checkpoint(tmp_path / "last.ckpt")

    resumed = make_detector()
    trainer = fit(
        ToyModule(), callbacks=[resumed], ckpt_path=tmp_path / "last.ckpt", max_epochs=1
    )

    assert trainer.global_step == 20
    assert resumed.state_dict() == detector.state_dict()
    assert resumed.loss_mean_logs["l"] > 5
    assert "song" in resumed.outlier_logs["l"]


def test_outlier_detector_writes_one_file_per_process(tmp_path):
    detector: Any = OutlierDetector(tmp_path, log_key="x")
    detector.outlier_logs["l"]["song"] = {"name": "song", "outlier_score": 1.0}

    for rank, world_size in ((0, 1), (0, 2), (1, 2)):
        trainer = SimpleNamespace(global_rank=rank, world_size=world_size)
        detector.on_validation_epoch_end(trainer, None)

    assert {file.name for file in tmp_path.iterdir()} == {
        "l_outliers.tsv",
        "l_outliers_rank0.tsv",
        "l_outliers_rank1.tsv",
    }


@pytest.mark.parametrize("same_batch", [False, True])
def test_outliers_of_several_optimizers(fit, tmp_path, same_batch):
    module: Any = ToyModule(("g", "d"))
    module.same_batch = same_batch
    # two losses with the same name
    for name in ("g", "d"):
        module.losses[name] = lambda y=f"y_{name}", **values: {"adv": values[y] ** 2}
    detector: Any = OutlierDetector(tmp_path, "key", start_step=0, sd_threshold=-100)
    samples = [{"x": torch.rand(4), "key": str(i)} for i in range(8)]
    loader = torch.utils.data.DataLoader(samples, batch_size=2)  # ty: ignore

    fit(module, val=True, loader=loader, callbacks=[detector])

    assert set(detector.loss_mean_logs) == {"g/adv", "d/adv"}
    files = {file.name for file in tmp_path.glob("*.tsv")}
    assert files == {"g_adv_outliers.tsv", "d_adv_outliers.tsv"}


def test_warmer_sets_nested_attribute(fit):
    module: Any = ToyModule()
    module.g.weight_of_loss = 0

    fit(module, callbacks=[WarmerScheduler("g.weight_of_loss", warmup_steps=40)])

    assert module.g.weight_of_loss == 0.5


def test_warmer_counts_batches(fit):
    module: Any = ToyModule(("g", "d"))
    module.same_batch = True
    module.weight = 0
    fit(module, callbacks=[WarmerScheduler("weight", warmup_steps=20, start_step=10)])
    assert module.weight == 0.5
