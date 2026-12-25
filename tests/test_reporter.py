from conftest import ToyModule


def test_delayed_media_is_logged(fit):
    trainer = fit(ToyModule(), val=True)

    names = [name for _, name in trainer.logger.media]
    # 20 steps with log_every_n_steps=10, and only the first validation batch
    assert names.count("delayed_g") == 2
    assert names.count("val_delayed_g") == 1
