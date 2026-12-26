"""Small versions of the models in the example configs."""

import lightning as L
import torch
from torch import nn

from lightningtools import reporter

SIZE = 4


class Data(torch.utils.data.Dataset):
    """The label says which value of image is the largest."""

    def __len__(self):
        return 64

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(index)
        label = index % SIZE
        image = torch.randn(SIZE, generator=generator) * 0.1
        image[label] += 2
        return {
            "image": image,
            "label": label,
            "noise": torch.randn(SIZE, generator=generator),
            "tokens": (torch.arange(6) + index) % 10,
        }


class Net(nn.Module):
    """Takes and returns SIZE values, unless set otherwise."""

    def __init__(self, out=SIZE):
        super().__init__()
        self.linear = nn.Linear(SIZE, out)

    def forward(self, x):
        return self.linear(x)


class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(SIZE + 1, SIZE)

    def forward(self, x, t):
        return self.linear(torch.cat([x, t[:, None]], 1))


class LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 16)
        self.out = nn.Linear(16, 10)

    def forward(self, tokens):
        return self.out(self.embedding(tokens))


def accuracy(logits, label):
    reporter.report("reported", 1)
    return (logits.argmax(-1) == label).float().mean()


def add_noise(image):
    t = torch.rand(len(image), device=image.device)
    noise = torch.randn_like(image)
    return {
        "x": noise + (image - noise) * t[:, None],
        "t": t,
        "target": image - noise,
    }


def next_token(logits, tokens):
    return nn.functional.cross_entropy(
        logits[:, :-1].flatten(0, 1), tokens[:, 1:].flatten()
    )


def reconstruction(fake, image):
    return (fake - image).abs().mean()


def generator_loss(score_fake):
    return nn.functional.softplus(-score_fake).mean()


def discriminator_loss(score_fake, score_real):
    return (
        nn.functional.softplus(score_fake) + nn.functional.softplus(-score_real)
    ).mean()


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
