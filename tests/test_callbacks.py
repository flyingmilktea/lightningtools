from types import SimpleNamespace
from typing import Any

import torch
from conftest import ToyModule

from lightningtools.callbacks import OutlierDetector


def test_outlier_detector_ignores_skipped_steps(fit, tmp_path):
    module: Any = ToyModule()
    # an empty loss set makes training_step and validation_step return None
    module.losses = {"g": lambda **kwargs: {}, "val": lambda **kwargs: {}}
    detector = OutlierDetector(tmp_path / "outliers", log_key="x")

    trainer = fit(module, val=True, callbacks=[detector])

    assert trainer.global_step == 0
    assert not detector.outlier_logs


def test_outlier_detector_keeps_statistics_on_resume(fit, tmp_path):
    def make_detector() -> Any:
        return OutlierDetector(tmp_path / "outliers", log_key="x", start_log=0)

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
