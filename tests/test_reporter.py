import lightning as L
import torch
from conftest import ToyModule

from lightningtools import reporter


def test_delayed_media_is_logged(fit):
    trainer = fit(ToyModule(), val=True)

    names = [name for _, name in trainer.logger.media]
    # 20 steps with log_every_n_steps=10, and only the first validation batch
    assert names.count("delayed_g") == 2
    assert names.count("val_delayed_g") == 1


def test_media_is_logged_for_every_optimizer(fit):
    trainer = fit(ToyModule(("g", "d")))

    names = [name for _, name in trainer.logger.media]
    for name in ("direct_g", "direct_d", "delayed_g", "delayed_d"):
        assert names.count(name) == 2, name


def test_register_dict():
    reporter.register_dict({"audio": str, "image": repr})

    assert reporter.write_fns["audio"] is str
    assert reporter.write_fns["image"] is repr


class PlainLightningModule(L.LightningModule):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(4, 1)

    def training_step(self, batch, batch_idx):
        loss = (self.layer(batch["x"]) ** 2).mean()
        reporter.report("loss", loss)
        reporter.report("direct", tag="media", value=1)
        reporter.delayed_report("delayed", tag="media", value=1)
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


def test_reporter_works_with_any_lightning_module(fit):
    trainer = fit(PlainLightningModule())

    names = [name for _, name in trainer.logger.media]
    assert names.count("direct") == 2
    assert names.count("delayed") == 2
    assert "loss" in trainer.callback_metrics
