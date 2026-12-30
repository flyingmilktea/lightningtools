"""Loops around a network for inference. Only depends on torch.

A sampler is any function that takes a network as its first argument, followed by inputs and
settings. Inputs are arguments without a default, which are values of the batch or previous
outputs. Settings are those with a default, and are only set in the config. **kwargs gets all
other values, also for inputs that are optional. The network is called with keyword
arguments and returns a dict, same as methods in a pipeline. Arguments that the network
does not have are ignored. Samplers return a dict, or a single value that will be named `sample`.
"""

from collections.abc import Callable
from typing import Any

import torch

Network = Callable[..., dict[str, Any]]


def euler(
    network: Network,
    noise: torch.Tensor,
    steps: int = 25,
    state: str = "x",
    time: str = "t",
    velocity: str = "velocity",
    **conditions: Any,
) -> torch.Tensor:
    """Integrate a flow matching model from noise at t=0 to data at t=1.

    state, time and velocity are the names used by the network.
    """
    x = noise
    for i in range(steps):
        t = torch.full((len(x),), i / steps, dtype=x.dtype, device=x.device)
        x = x + network(**(conditions | {state: x, time: t}))[velocity] / steps
    return x


def autoregressive(
    network: Network,
    prompt: torch.Tensor,
    max_new_tokens: int = 128,
    eos: int | None = None,
    temperature: float = 0,
    tokens: str = "tokens",
    logits: str = "logits",
    cache: str | None = None,
    **conditions: Any,
) -> torch.Tensor:
    """Extend prompt one token at a time, greedily when temperature is 0.

    Sequences that are finished are filled with eos. tokens and logits are the names used
    by the network.

    By default, the network runs on the whole sequence for each token. To only run it on
    the new one, set cache to the name of an output that it takes back in the next call.
    That argument has to be optional, as it is left out for the prompt.
    """
    sequence = prompt
    inputs = {tokens: prompt}
    finished = torch.zeros(len(prompt), dtype=torch.bool, device=prompt.device)
    for _ in range(max_new_tokens):
        outputs = network(**(conditions | inputs))
        last = outputs[logits][:, -1]
        if temperature == 0:
            token = last.argmax(-1)
        else:
            token = torch.multinomial((last / temperature).softmax(-1), 1)[:, 0]
        if eos is not None:
            token = token.masked_fill(finished, eos)
            finished = finished | (token == eos)
        sequence = torch.cat([sequence, token[:, None]], 1)
        if cache is None:
            inputs = {tokens: sequence}
        else:
            inputs = {tokens: token[:, None], cache: outputs[cache]}
        if finished.all():
            break
    return sequence
