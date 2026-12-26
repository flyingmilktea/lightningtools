"""Only for tests, next to the models in examples/recipes."""

import lightning as L


class Interrupt(L.Callback):
    """Same as ctrl-c after the given step."""

    def __init__(self, step):
        self.step = step

    def on_train_batch_end(self, trainer, pl_module, *args, **kwargs):
        if trainer.global_step == self.step:
            raise KeyboardInterrupt


def shift(image):
    """An augmentation that is easy to notice."""
    return {"image": image + 100}


def warmup(step, steps=2):
    return min(1, (step + 1) / steps)


def as_tuples(batch):
    return batch["image"], batch["label"]
