# Lightning tools

Train PyTorch models from a config, on top of
[PyTorch Lightning](https://github.com/Lightning-AI/pytorch-lightning) and
[Hydra](https://hydra.cc). The config lists the model, losses, optimizer and data, which are
connected by the names of values. A trained model can be exported to run with only torch.

Inspired by the configs of [SpeechBrain](https://github.com/speechbrain/speechbrain).

## Install

| Install | For |
| --- | --- |
| `lightningtools` | Running exported models, only needs torch |
| `lightningtools[train]` | Training |
| `lightningtools[train,ray]` | Training with ray datasets |

## Getting started

The [MNIST example](examples/mnist) covers training, resuming, export and prediction. The
[recipes](examples/recipes) have a small config for each use case, such as a GAN.

Put the config in `configs/config.yaml` and run `lightning_trainer` from the folder that has
`configs`. The simplest config has one model and one optimizer:

```yaml
model: {_target_: my_project.Classifier}
inputs: {x: image}          # argument of the model: name in the batch
output: logits              # name for the result of the model
loss:
  ce: {fn: torch.nn.functional.cross_entropy, inputs: {input: logits, target: label}}
metrics:                    # logged, but not trained on
  accuracy: my_project.metrics.accuracy
optimizer: {_target_: torch.optim.AdamW, lr: 1e-3}

data:
  train: {_target_: datasets.load_dataset, path: my/dataset, split: train}
  val: {_target_: datasets.load_dataset, path: my/dataset, split: validation}
  batch_size: 128
trainer: {max_epochs: 3}    # arguments of lightning.Trainer
```

Losses and metrics are the path of a function. Arguments are matched by name with the
batch and the outputs of the model, unless `inputs` says otherwise.

`_target_` creates an object or calls a function, with the rest as arguments. See
[Config](docs/config.md#creating-objects-and-passing-functions) for how to pass on a function
instead of calling it.

A misspelled setting is an error, also at the top level if it looks like one of ours. Other
settings at the top level are left to your project.

Before training, a summary shows what is going to run. Check it after changing the config, for
things that are missing or are not what you meant:

```
┌───────────┬───────────────────────────────────────────────────────┐
│ stage     │ none                                                  │
│ train     │ add_noise(image)  (train only)                        │
│           │ encoder(x=image) → latent                             │
│           │ decoder(x=latent) → reconstruction                    │
│ loss      │ mse: mse_loss(input=reconstruction, target=image)     │
│ metrics   │ none                                                  │
│ optimizer │ AdamW, lr 0.001                                       │
│ scheduler │ none                                                  │
│ clipping  │ none                                                  │
│ export    │ encoder → decoder                                     │
└───────────┴───────────────────────────────────────────────────────┘
```

Each run writes to a new folder, `outputs/<date>/<time>`: metrics in `metrics.csv`, the
checkpoint in `last.ckpt`, and the config in `.hydra`. Names of metrics start with `valid/`, or
with `train_` and the name of the optimizer, which is `main` if there is only one.

The random seed is 42, unless you set `seed`.

## Coming from a training loop

| In your loop | In the config |
| --- | --- |
| `for image, label in loader` | `data`, with `names: [image, label]` |
| Preparing a batch | `transform` in `data`, or a node with `fn` in `pipeline` to run it on the GPU |
| Augmentation | A node with `train_only: true` |
| `model(x)` | `model`, `inputs` and `output`, or `pipeline` |
| `loss = a + 0.1 * b` | An entry in `loss` for each, with `scale: 0.1` |
| `optimizer.step()`, `loss.backward()` | `optimizer` |
| `clip_grad_norm_(parameters, 1.0)` | `gradient_clip_val: 1.0` in `trainer` |
| `(loss / 4).backward()`, and a step every 4 batches | `accumulate_grad_batches: 4` in `trainer` |
| `scheduler.step()` after each batch | `scheduler` and `scheduler_interval: step` |
| `scheduler.step()` after each epoch | `scheduler` and `scheduler_interval: epoch` |
| Accuracy in the validation loop | `metrics` |
| `torch.save` | Nothing, see [Stopping and resuming](docs/training.md#stopping-and-resuming) |

## Common commands

```sh
lightning_trainer trainer.max_epochs=5 optimizer.lr=0.01                 # change any setting
lightning_trainer last_ckpt=path/to/last.ckpt resume=true \
    trainer.max_epochs=10                                                # resume, up to epoch 10 in total
lightning_trainer hydra.run.dir=runs/baseline                            # name a run, asks to resume it next time
lightning_trainer stage=finetune last_ckpt=path/to/last.ckpt             # fine-tune in a stage
lightning_export last_ckpt=path/to/last.ckpt export.dir=deploy           # export
```

Run an exported model without the config, the model code or any training library:

```python
from lightningtools.runtime import load

pipeline = load("deploy", device="cuda")
logits = pipeline(image=images)["logits"]
```

## More

| To | Add | Example |
| --- | --- | --- |
| Schedule the learning rate | `scheduler`, with `scheduler_interval` set to `step` or `epoch`, or `scheduler_monitor` for `ReduceLROnPlateau` | [scheduler.yaml](examples/recipes/configs/scheduler.yaml) |
| Clip gradients | `gradient_clip_val` in `trainer`, which limits their norm | |
| Chain several modules | names in `model`, and `pipeline` | [chain.yaml](examples/recipes/configs/chain.yaml) |
| Train diffusion or flow matching | `inference` with a sampler | [flow_matching.yaml](examples/recipes/configs/flow_matching.yaml) |
| Generate tokens | `sampler` | [language_model.yaml](examples/recipes/configs/language_model.yaml) |
| Use several optimizers, as in a GAN | `optimizers` | [gan.yaml](examples/recipes/configs/gan.yaml) |
| Train in stages | a file in `configs/stage` | [adversarial.yaml](examples/recipes/configs/stage/adversarial.yaml) |

| Page | What it covers |
| --- | --- |
| [Config](docs/config.md) | Pipelines, several optimizers, stages, and passing functions |
| [Data](docs/data.md) | Kinds of datasets, naming values, transforms, and samples that fail to load |
| [Training](docs/training.md) | Console output, resuming, checkpoint paths, averaged weights, `torch.compile` |
| [Deployment](docs/deployment.md) | Exporting, samplers, and averaging checkpoints |
| [Extending](docs/extending.md) | Your own `LightningModule`, and logging from model code |

## Development

```sh
make install-dev                    # environment and pre-commit hooks
uv run pytest                       # tests
uv run pre-commit run --all-files   # linting, formatting and type checking
```

## TODO

- [ ] Grouped batching based on data length.
- [ ] Think of a shorter name
- [ ] Enable multi-gpu processing
