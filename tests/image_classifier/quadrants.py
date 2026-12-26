import numpy as np
import ray


def make_dataset(size, seed):
    """8x8 noise images, the label is the quadrant that is brighter."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(4, size=size)
    images = rng.normal(size=(size, 1, 8, 8)).astype(np.float32)
    for i, label in enumerate(labels):
        row, col = divmod(int(label), 2)
        images[i, 0, row * 4 : row * 4 + 4, col * 4 : col * 4 + 4] += 1
    return ray.data.from_items(
        [
            {"image": image, "label": int(label)}
            for image, label in zip(images, labels, strict=True)
        ]
    )
