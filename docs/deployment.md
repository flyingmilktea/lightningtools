# Deployment

Write the inference pipeline of a checkpoint to a folder, using the same config as in
training. This fails if the exported pipeline gives different results. It needs torch 2.6 or newer,
and 2.10 for a sampler with a `cache`.

```sh
lightning_export last_ckpt=last.ckpt export.dir=deploy
```

If it was trained in a stage, add the same one, such as `stage=finetune`.
The folder is enough to
[run the model](../README.md#common-commands), without the config, the model code or any training
library.

## Samplers

Set a sampler for models that run in a loop, or write your own as a function, see
[samplers.py](../src/lightningtools/samplers.py). It goes next to `model`, or on a node of
`inference`:

```yaml
sampler:
  _target_: lightningtools.samplers.autoregressive  # or euler for flow matching
  max_new_tokens: 128
  cache: cache  # optional, an output that the network takes back for the next token
```

Arguments of a sampler without a default, such as `noise`, are values of the batch or of nodes
before it. Those with a default, such as `steps`, are settings, which only come from the config. For
an input that is optional, add `**kwargs` to your sampler, which gets all values that are left.

An exported pipeline lets you change settings for each call:

```python
pipeline(noise=noise, settings={"steps": 50})
```

## Options

```yaml
export:
  dir: deploy
  # inputs to trace with, at least 2 samples. Defaults to the first validation batch
  example:
    prompt: {_target_: torch.randint, high: 100, size: [2, 5]}
  # dimensions that can change size, defaults to only the first one
  dynamic:
    tokens: [0, 1]
  # nodes that torch.export cannot handle, such as decoder or encoder.encode for a method.
  # Saves weights, and needs the model code to run
  fallback: [decoder]
```

## Averaging checkpoints

Export can average the weights of several checkpoints. Keep them in training:

```yaml
trainer:
  callbacks:
    - _target_: lightning.pytorch.callbacks.ModelCheckpoint
      filename: "{epoch}"
      save_top_k: -1  # all of them
      save_last: true
      save_on_exception: true
```

Then pick the ones to average, with a pattern or a list:

```sh
lightning_export 'export.checkpoints=run/epoch=*.ckpt'                   # equal parts
lightning_export 'export.checkpoints=run/epoch=*.ckpt' export.decay=0.5  # later ones count more
lightning_export 'export.checkpoints=[run/epoch=7.ckpt,run/epoch=9.ckpt]'
lightning_export last_ckpt=run/epoch=7.ckpt                              # only this one
```

With `decay`, each checkpoint in order of training steps keeps that part of the average before
it. For checkpoints of a run with `EMAWeightAveraging`, `export.regular_weights=true` takes the
weights before averaging in training. Statistics of batch norm are averaged too, which is not
exact.
