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
