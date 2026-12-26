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

## Install

| Install | For |
| --- | --- |
| `lightningtools` | Running exported models, only needs torch |
| `lightningtools[train]` | Training |
| `lightningtools[train,ray]` | Training with ray datasets |

## Usage

Put the config in `configs/config.yaml` and run `lightning_trainer` from the folder that has
`configs`. The simplest config has one model and one optimizer, see the full
[MNIST config](examples/mnist/configs/config.yaml):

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

`_target_` creates an object or calls a function, with the rest as arguments. `optimizer`,
`scheduler` and `sampler` are different: the library calls them later, and adds the
parameters, optimizer or network they need. Anywhere else, add `_partial_: true` to pass on a
function with some arguments set, instead of its result:

```yaml
loss:
  ce:
    fn: {_target_: torch.nn.functional.cross_entropy, _partial_: true, label_smoothing: 0.1}
    inputs: {input: logits, target: label}
```

| To | Add | Example |
| --- | --- | --- |
| Schedule the learning rate | `scheduler`, with `scheduler_interval` set to `step` or `epoch`, or `scheduler_monitor` for `ReduceLROnPlateau` | [scheduler.yaml](tests/project/configs/scheduler.yaml) |
| Clip gradients | `gradient_clip_val` in `trainer`, which limits their norm | |
| Chain several modules | names in `model`, and `pipeline` | [chain.yaml](tests/project/configs/chain.yaml) |
| Train diffusion or flow matching | `inference` with a sampler | [flow.yaml](tests/project/configs/flow.yaml) |
| Generate tokens | `sampler` | [ar.yaml](tests/project/configs/ar.yaml) |
| Use several optimizers, as in a GAN | `optimizers` | [gan.yaml](tests/project/configs/gan.yaml) |
| Train in stages | a file in `configs/stage` | [adversarial.yaml](tests/project/configs/stage/adversarial.yaml) |

A misspelled setting is an error, also at the top level if it looks like one of ours. Other
settings at the top level are left to your project.

The random seed is 42, unless you set `seed`.

To log the learning rate, add
`{_target_: lightning.pytorch.callbacks.LearningRateMonitor}` to `callbacks` of the trainer.

Each run writes to a new folder, `outputs/<date>/<time>`: metrics in `metrics.csv`, the
checkpoint in `last.ckpt`, and the config in `.hydra`. Names of metrics start with `valid/`, or
with `train_` and the name of the optimizer, which is `main` if there is only one.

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

The table above it has the parameters and FLOPs of each module. FLOPs are those of one training
sample, without the backward pass. They stay 0 for streaming and ray datasets, and with several
GPUs.

`enable_model_summary: false` in `trainer` turns both off.

### From a training loop

| In your loop | In the config |
| --- | --- |
| `for image, label in loader` | `data`, with `names: [image, label]` |
| Preparing a batch | `transform` in `data`, or a node with `fn` in `pipeline` to run it on the GPU |
| Augmentation | A node with `train_only: true` |
| `model(x)` | `model`, `inputs` and `output`, or `pipeline` |
| `loss = a + 0.1 * b` | An entry in `loss` for each, with `scale: 0.1` |
| `optimizer.step()`, `loss.backward()` | `optimizer` |
| `clip_grad_norm_(parameters, 1.0)` | `gradient_clip_val: 1.0` in `trainer` |
| `scheduler.step()` after each batch | `scheduler` and `scheduler_interval: step` |
| `scheduler.step()` after each epoch | `scheduler` and `scheduler_interval: epoch` |
| Accuracy in the validation loop | `metrics` |
| `torch.save` | Nothing, see [Stopping and resuming](#stopping-and-resuming) |

A function as an argument, such as for `LambdaLR`, needs `_partial_: true`:

```yaml
scheduler:
  _target_: torch.optim.lr_scheduler.LambdaLR
  lr_lambda: {_target_: my_project.warmup, _partial_: true}   # def warmup(step): ...
scheduler_interval: step
```

### Pipelines

A pipeline is a list of nodes, which run in order. Each node calls a module or a function, and
can use the values of the batch and of all nodes before it:

```yaml
pipeline:
  - {fn: my_project.add_noise, train_only: true}   # def add_noise(image): return {"image": ...}
  - {module: encoder, inputs: {x: image}, output: latent}
  - {module: decoder, inputs: {x: latent}, output: reconstruction}
```

| Option of a node | |
| --- | --- |
| `module` | Name of a module in `model` |
| `fn` | Path of a function to call. With `module`, name of its method instead of `forward` |
| `inputs` | `{argument: name of the value}`, for those with different names |
| `output` | Name of the result. Leave it out if it returns a dictionary, whose keys are the names |
| `train_only` | Skip it in validation, inference and export, such as augmentation. Return it under the name of its input, so that the next nodes also work without it |
| `freeze` | Run it without gradients |
| `start_step` | Skip it before this training step |
| `cond` | Skip it if false |
| `sampler` | Function that calls the module in a loop, see [Deployment](#deployment) |
| `overwrite` | Do not warn when it replaces a value that it does not take as input |

`loss` can have several entries, which are added up. They also take `start_step`, and `scale` to
multiply them with.

`pipeline` is what runs in training and validation. `inference` is what gets exported, and is a
list of nodes too. With one optimizer you can leave it out to use `pipeline`. With several, each
optimizer has a complete pipeline of its own, including any augmentation, so `inference` has to
be set:

```yaml
inference:
  - {module: encoder, inputs: {x: image}, output: latent}
  - {module: decoder, inputs: {x: latent}, output: reconstruction}
```

| Option of each entry in `optimizers` | |
| --- | --- |
| `params` | Names of the modules in `model` that it trains |
| `optimizer`, `scheduler`, `pipeline`, `loss` | Same as at the top level with one optimizer |
| `repeat` | Number of turns in a row, 1 by default |

Optimizers take turns, one batch each. `same_batch: true` at the top level runs all of them on
every batch.

To use a module of another library in your own way, set `fn` to the path of a function. It
gets the module as its first argument, and the weights keep their names:

```yaml
model:
  llm: {_target_: transformers.LlamaForCausalLM.from_pretrained, _args_: [my/model]}
pipeline:
  - {module: llm, fn: my_project.steps.forward}   # def forward(llm, tokens): ...
```

### Stages

Use a stage to train in several runs with different settings, such as pretraining and then
fine-tuning. It is a file in `configs/stage` with only what is different from the main config:

```yaml
# configs/stage/finetune.yaml
optimizer: {lr: 1e-5}
trainer: {max_epochs: 2}
```

Select it on the command line, and start from the weights of the run before it:

```sh
lightning_trainer stage=finetune last_ckpt=path/to/last.ckpt
lightning_export stage=finetune last_ckpt=path/to/finetuned.ckpt
```

This is a new run that starts at epoch 0, so `max_epochs` is the number of epochs of the stage.

Dictionaries are merged, lists are replaced, and `null` removes an entry. To go from one
optimizer to several, a stage therefore sets `optimizer`, `pipeline` and `loss` to `null` and
adds `optimizers`, see [adversarial.yaml](tests/project/configs/stage/adversarial.yaml).

When a stage changes a `_target_`, for example to another optimizer, the arguments of the old
one are dropped. Set the ones to keep again.

### Data

Each sample has to be a dictionary, and its keys are the names used in the rest of the config:

```python
def __getitem__(self, index):
    return {"image": self.images[index], "label": self.labels[index]}
```

For datasets that return tuples, such as those of torchvision, name the values in the config:

```yaml
data:
  train: {_target_: my_project.Digits}
  names: [image, label]
```

`train` and `val` can be Hugging Face datasets (also streaming), PyTorch datasets, ray
datasets or a `DataLoader`. Images of Hugging Face datasets become tensors of integers from 0
to 255, which needs `pillow`. `transform` is a function applied to each batch. All other
options go to the loader, such as `batch_size` and `num_workers`.

A sample that fails to load is skipped with a warning, so the batch gets smaller. If a whole
batch fails, the one next to it is used twice. Training stops when more than 100 samples fail,
counted separately for training and validation. Change the limit with `skip_errors`, or set it
to 0 to stop at the first error. This does not work for streaming and ray datasets or a finished
`DataLoader`, where any error stops the run. Errors in `collate_fn` and `transform` always do.

### Console output

The progress bar shows the loss. Set `print_results: true`, also as `print_results=true` on the
command line, to print a line with the results of each validation.

### Stopping and resuming

`last.ckpt` is saved after each epoch, on errors and on Ctrl-C (with lightning 2.5.3 or newer).
Continue with

```sh
lightning_trainer last_ckpt=path/to/last.ckpt load_optimizer=true trainer.max_epochs=7
```

`trainer.max_epochs` is the total, so 7 trains 2 more after a run of 5. Without
`load_optimizer=true` only the weights are loaded, and training starts again at epoch 0.

If you set your own `ModelCheckpoint` in the callbacks, add `save_on_exception: true` to it.

### Where checkpoints are saved

Set the folder of the whole run, with its checkpoint, metrics and config:

```sh
lightning_trainer hydra.run.dir=runs/exp1   # saves runs/exp1/last.ckpt
```

A checkpoint that is already there is kept, and the new one is called `last-v1.ckpt`. The last
line of the output has the path. To choose where and which checkpoints are saved, replace the
default one:

```yaml
trainer:
  callbacks:
    - _target_: lightning.pytorch.callbacks.ModelCheckpoint
      dirpath: checkpoints/exp1   # from the folder where the command runs
      filename: "{epoch}"
      save_last: true             # also as last.ckpt
      save_on_exception: true     # also on errors and Ctrl-C
```

### Averaged weights

An exponential moving average of the weights often gives better samples from generative models.
It needs lightning 2.6 or newer:

```yaml
trainer:
  callbacks:
    - {_target_: lightning.pytorch.callbacks.EMAWeightAveraging, decay: 0.999}
```

Validation, `lightning_export` and fine-tuning then use the averaged weights, and resuming
continues with the regular ones. With several optimizers, every turn counts as a step of the
average.

### torch.compile

`compile: true` compiles all modules in training, also as `compile=true` on the command line. Or
pick some of them, with arguments of `torch.compile`:

```yaml
compile:
  generator: {mode: reduce-overhead}
```

Only calls of the module itself are compiled, not other methods set with `fn`. Small models may not
get faster, so compare first. Exporting always uses the regular model.

### Your own LightningModule

```yaml
lightning_module: {_target_: my_project.MyModule}
```

Inherit from `BaseLightningModule` to add things such as `log_eval`, and keep the rest of the
config as it is. Arguments of your own go next to `_target_`.

### Reporting from model code

```python
from lightningtools import reporter

reporter.report("attention_entropy", entropy)
reporter.report("sample", tag="audio", wav=wav)  # after reporter.register("audio", fn)
```

It does nothing in deployment. For your own `Trainer` with a plain `LightningModule`, add
`lightningtools.ReporterCallback()` to its callbacks. Without lightning:

```python
from lightningtools import WandbWriter, reporter

with reporter.run(WandbWriter(), log_every=50) as run:
    for step, batch in enumerate(loader):
        run.set_step(step)
        loss = model(batch)
```

## Deployment

Write the inference pipeline of a checkpoint to a folder, using the same config as in
training. This fails if the exported pipeline gives different results.

```sh
lightning_export last_ckpt=last.ckpt export.dir=deploy
```

If it was trained in a stage, add the same one, such as `stage=finetune`.

Run it without the config, the model code or any training library:

```python
from lightningtools.runtime import load

pipeline = load("deploy", device="cuda")
logits = pipeline(image=images)["logits"]
```

Set a sampler for models that run in a loop, or write your own as a function or a class, see
[samplers.py](src/lightningtools/samplers.py). It goes next to `model`, or on a node of
`inference`:

```yaml
sampler:
  _target_: lightningtools.samplers.autoregressive  # or euler for flow matching
  max_new_tokens: 128
  cache: cache  # optional, an output that the network takes back for the next token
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
  # nodes that torch.export cannot handle. Saves weights, and needs the model code to run
  fallback: [decoder]
```

### Averaging checkpoints

Export can average the weights of several checkpoints, so that you can compare averages without
training again. Keep the checkpoints in training:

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

## Moving from the old config form

Configs with `modules`, `methods` and `loss_sets` do not work anymore. Checkpoints keep loading
if modules keep their names.

| Old | New |
| --- | --- |
| `lightning_module.model.modules` | `model`, with modules by name instead of factories |
| `methods` | `fn: name_of_method` in nodes of a pipeline, `forward` by default |
| `buffers` | `register_buffer` in the module that uses them |
| `pipelines`, `loss_functions`, `loss_sets` | `pipeline` and `loss`, in `optimizers` if there are several |
| `inference_pipeline` | `inference` |
| `param_group`, `optimizer_order`, `configure_optimizers` | `optimizers`, with `params` and `repeat` |
| `train_stage` | files in `configs/stage` |
| `data_module.data_module` | `data` |
| `train_dataset`, `val_dataset` | `train`, `val` |

Other changes:

- `lightningtools.scheduler` is now `lightningtools.callbacks`, and `NoamLR` is in
  `lightningtools.lr_schedulers`.
- `build_module` and `load_pretrained_module` are in `lightningtools.loading`, and
  `python -m lightningtools.trainer` is now `lightning_trainer`.
- `optimizer_idx_map` is now `optimizer_order`, and `max_epoch_each_stage` of
  `SwitchDataLoaderScheduler` is `max_epoch_each_phase`.
- Modules cannot call `self.module()` anymore, pass values through the pipeline instead.
- Training needs `lightningtools[train]`, and `ray` if used.
- Old checkpoints with `NoamLR` contain an optimizer, which torch refuses to load.
  `lightning_trainer` handles this. In your own script, call `trainer.fit` inside
  `lightningtools.loading.ignore_pickled_optimizers(path)`.
- `reporter` is not a callback anymore. `BaseLightningModule` and `lightning_trainer` add the
  new one, otherwise use `ReporterCallback()`.
- `scheduler_interval` has no default anymore, it was `epoch`.
- `nonechucks` and `hyperpyyaml` are not installed anymore, add them to your project if used.
- `safe` of `DataModule` is replaced by `skip_errors`, which is on by default.

## Setup

`make install-dev`

## Linting and formatting

`uv run pre-commit run --all-files`

## Type checking

`uv run ty check`

## Testing

`uv run pytest`

## TODO
- [ ] Grouped batching based on data length.
- [ ] Think of a shorter name
- [ ] Enable multi-gpu processing
