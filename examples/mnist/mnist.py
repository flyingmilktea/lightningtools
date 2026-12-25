import io

import numpy as np
import ray
import torch
from datasets import load_dataset
from PIL import Image

from lightningtools import reporter


def decode(row):
    """Images of huggingface datasets arrive in ray as png files."""
    image = Image.open(io.BytesIO(row["image"]["bytes"]))
    return {
        "image": np.asarray(image, dtype=np.float32)[None] / 255,
        "label": row["label"],
    }


def make_dataset(split):
    # mnist is public. Without token=False, an expired login would make this fail
    dataset = load_dataset("ylecun/mnist", split=split, token=False)
    return ray.data.from_huggingface(dataset).map(decode)


def cross_entropy(logits, label):
    reporter.report("accuracy", (logits.argmax(-1) == label).float().mean())
    return torch.nn.functional.cross_entropy(logits, label)
