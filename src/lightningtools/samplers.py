"""Loops around a network for inference. Only depends on torch.

A sampler is any function that takes a network as its first argument, followed by values
from the batch, previous outputs or the config. The network is called with keyword
arguments and returns a dict, same as methods in a pipeline. It ignores arguments it does
not use. Samplers return a dict, or a single value that will be named `sample`.
"""

import torch


def euler(
    network,
    noise,
    steps=25,
    state="x",
    time="t",
    velocity="velocity",
    **conditions,
):
    """Integrate a flow matching model from noise at t=0 to data at t=1.

    state, time and velocity are the names used by the network.
    """
    x = noise
    for i in range(steps):
        t = torch.full((len(x),), i / steps, dtype=x.dtype, device=x.device)
        x = x + network(**(conditions | {state: x, time: t}))[velocity] / steps
    return x


def autoregressive(
    network,
    prompt,
    max_new_tokens=128,
    eos=None,
    temperature=0,
    tokens="tokens",
    logits="logits",
    cache=None,
    **conditions,
):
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
