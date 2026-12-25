# Lightning tools
Customization on top of pytorch-lightning for quick and easy experimentations. Inspired by

1. [Speechbrain's](https://github.com/speechbrain/speechbrain) mixed yaml configuration, dependency injection and code customization approach.
2. [Pytorch-lightning's](https://github.com/PyTorchLightning/pytorch-lightning) Modular approach.
3. [AWS Cloudformation's](https://aws.amazon.com/cloudformation/) Infrastucture-as-code

## Principles
- Plug-and-playable loss functions, models, data-modules and loggers.
- Configuration-as-code
- Pass by name, minimal pass by position
- Functional and high composability
- Dependency injection

## Getting started

The [MNIST example](examples/mnist) covers training, resuming, export and prediction.

## Usage

One model and one optimizer only need a short config, no python code. See
[examples/image_classifier](examples/image_classifier/configs/config.yaml):

```yaml
lightning_module:
  _target_: lightningtools.trainer.BaseLightningModule
  model: ...                  # any torch.nn.Module
  inputs: {input: image}      # argument of the model: name in the batch
  output: logits              # name for the result of the model
  loss:
    ce:
      fn: ...                 # any function or module
      inputs: {input: logits, target: label}
  optimizer:
    _target_: torch.optim.AdamW
    _partial_: true
    lr: 0.01
```

`inputs` can be left out when argument names already match. Run it with

```sh
cd examples/image_classifier
uv run python -m lightningtools.trainer
```

Use `model`, `lossfuncs` and `optimizer_order` for multiple optimizers or stages.

## Deployment

Write the inference pipeline of a checkpoint to a folder, using the same config as in
training. This fails if the exported pipeline gives different results.

```sh
uv run python -m lightningtools.export last_ckpt=last.ckpt export.dir=deploy
```

Run it without the config, the model code or any training library:

```python
from lightningtools.runtime import load

pipeline = load("deploy", device="cuda")
logits = pipeline(image=images)["logits"]
```

Set a sampler for models that run in a loop, or write your own as a function, see
[samplers.py](src/lightningtools/samplers.py). It goes next to `model` in the short
config, or on an item of `inference_pipeline` in the full config:

```yaml
sampler:
  _target_: lightningtools.samplers.autoregressive  # or euler for flow matching
  _partial_: true
  max_new_tokens: 128
```

Export options in the config:

```yaml
export:
  dir: deploy
  # inputs to trace with, at least 2 samples. Defaults to the first validation batch
  example:
    prompt: {_target_: torch.randint, high: 100, size: [2, 5]}
  # dimensions that can change size, defaults to only the first one
  dynamic:
    tokens: [0, 1]
```

## Setup

`make install-dev`

## Linting and formatting

`uv run pre-commit run --all-files`

## Type checking

`uv run ty check`

## Testing

`uv run pytest`

## TODO
- [ ] Dataloader design is not as plug-and-play as expected
- [ ] Grouped batching based on data length.
- [ ] Think of a shorter name
- [ ] Enable multi-gpu processing
