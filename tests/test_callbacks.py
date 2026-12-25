from typing import Any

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
