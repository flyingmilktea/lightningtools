"""An encoder with several methods that share its modules and settings."""

import copy

from models import SIZE
from torch import nn


def build(refresh_every=2):
    encoder = nn.Linear(SIZE, SIZE)
    head = nn.Linear(SIZE, SIZE)
    # not trained, but moved and saved like the others
    frozen = copy.deepcopy(encoder).requires_grad_(False)

    def encode(image):
        latent = encoder(image)
        return {"latent": latent, "predicted": head(latent)}

    def encode_target(image, step):
        # not in validation, which would change the training after it
        if encoder.training and step % refresh_every == 0:
            frozen.load_state_dict(encoder.state_dict())
        return {"target": frozen(image.flip(-1))}

    return {
        "modules": {"encoder": encoder, "head": head, "encoder_copy": frozen},
        "methods": {"encode": encode, "encode_target": encode_target},
    }
