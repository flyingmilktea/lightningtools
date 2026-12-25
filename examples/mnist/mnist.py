def scale(batch):
    """Images are loaded as integers from 0 to 255."""
    return batch | {"image": batch["image"].float() / 255}


def accuracy(logits, label):
    return (logits.argmax(-1) == label).float().mean()
