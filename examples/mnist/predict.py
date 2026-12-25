"""Run an exported model. Uses no config and no training code."""

import sys

import numpy as np
import torch
from datasets import load_dataset

from lightningtools.runtime import load

digits = load_dataset("ylecun/mnist", split="test[:10]", token=False)
images = np.stack([np.asarray(image, dtype=np.float32) for image in digits["image"]])

pipeline = load(sys.argv[1])
logits = pipeline(image=torch.from_numpy(images)[:, None] / 255)["logits"]

print("predicted:", logits.argmax(-1).tolist())
print("actual:   ", list(digits["label"]))
