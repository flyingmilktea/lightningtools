# Config

How to set up pipelines, stages and schedulers. The [README](../README.md) has the basics.

## Creating objects and passing functions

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

A function as an argument, such as for `LambdaLR`, needs `_partial_: true`:

```yaml
scheduler:
  _target_: torch.optim.lr_scheduler.LambdaLR
  lr_lambda: {_target_: my_project.warmup, _partial_: true}   # def warmup(step): ...
scheduler_interval: step
```

## Models

If a model only needs `forward`, set `_target_` to its class. If it needs anything more, write a
function that returns `modules` and `methods`:

```python
# my_project/speaker_encoder/resnet_vae.py
def build(num_dim=512):
    projector, resnet = nn.Conv1d(512, num_dim, 1), ResNet(num_dim)

    def encode(linspec):
        return {"speaker": resnet(projector(linspec))}

    return {
        "modules": {"projector": projector, "resnet": resnet},
        "methods": {"encode": encode},
    }
```

```yaml
model:
  speaker_encoder: {_target_: my_project.speaker_encoder.resnet_vae.build}
  decoder: {_target_: my_project.Decoder}
pipeline:
  - {module: speaker_encoder, fn: encode}   # fn is the name of a method
  - {module: decoder, inputs: {x: speaker}, output: audio}
```

- Methods can share any number of modules, settings and state. With `_target_`, you replace the
  whole model by another one that has the same methods.
- The name in `model`, here `speaker_encoder`, stands for all its modules in `params` and
  `compile`.
- Weights have the names in `modules`, such as `resnet.weight`, without that of the model. Two
  models cannot use the same one.
- Any function works, `build` is only a habit to have one file for each model.
- For a copy that is not trained, return it in `modules` after `requires_grad_(False)`, see
  [target_network.py](../examples/recipes/target_network.py).
- Only modules are moved to the GPU. Move other tensors in the method, with `table.to(x.device)`.

The same works for a model of another library, which keeps the names of its weights:

```python
def build(path):
    llm = AutoModelForCausalLM.from_pretrained(path)

    def predict(tokens):
        return {"logits": llm(input_ids=tokens).logits}

    return {"modules": {"llm": llm}, "methods": {"predict": predict}}
```

`fn` can also be a method of an ordinary module, such as `encode` of a codec from a library.

## Pipelines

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
| `module` | Name in `model` |
| `fn` | Path of a function to call. With `module`, name of its [method](#models) instead of `forward` |
| `inputs` | `{argument: name of the value}`, for those with different names |
| `output` | Name of the result. Leave it out if it returns a dictionary, whose keys are the names |
| `train_only` | Skip it in validation, inference and export, such as augmentation. Return it under the name of its input, so that the next nodes also work without it |
| `freeze` | Run it without gradients |
| `start_step` | Skip it before this [step](#steps) |
| `cond` | Skip it if false |
| `sampler` | Function that calls the module in a loop, see [Deployment](deployment.md) |
| `overwrite` | Do not warn when it replaces a value that it does not take as input |

`loss` can have several entries, which are added up. They also take `start_step`, `scale` to
multiply them with, and `train_only` to leave them out of validation. Use that for adversarial
losses, so that `valid/loss` can pick the best checkpoint:

```yaml
loss:
  mel: my_project.mel_loss
  adv: {fn: my_project.adversarial_loss, scale: 0.1, train_only: true}
```

`val_only` is the opposite. Use both to give a loss another weight in validation:

```yaml
loss:
  mel: {fn: my_project.mel_loss, scale: 90, train_only: true}
  mel_val: {fn: my_project.mel_loss, scale: 20, val_only: true, output: mel}   # logged as valid/mel
```

### Steps

A step is one training batch, counted over all epochs from 0. That is what `start_step` means, as
well as `step`, which every function can take as an argument. It is also the step in the logs. It
continues after resuming, and starts at 0 again in a new [stage](#stages).

`max_steps` of the trainer and the step in names of checkpoints are `global_step` of Lightning
instead, which counts updates. That is a different number with several optimizers, or with
`accumulate_grad_batches`.

While no loss of an optimizer has reached its `start_step`, its pipeline does not run in training,
so neither do functions in it that store a value for another optimizer.

`pipeline` runs in training and validation. `inference` is what gets exported, and is a list of
nodes too. With one optimizer, you can leave it out to use `pipeline`.

With several optimizers, each one has a complete pipeline of its own, including any
augmentation. Validation runs [only the first one](#several-optimizers), and `inference` has to
be set to export:

```yaml
inference:
  - {module: encoder, inputs: {x: image}, output: latent}
  - {module: decoder, inputs: {x: latent}, output: reconstruction}
```

### Several optimizers

| Option of each entry in `optimizers` | |
| --- | --- |
| `params` | Names in `model` that it trains |
| `optimizer`, `scheduler`, `pipeline`, `loss` | Same as at the top level with one optimizer |
| `gradient_clip_val` | Limit for its gradients, instead of the one in `trainer`. 0 for no limit |
| `repeat` | How often it runs in a row, 1 by default |

Every batch is used by all optimizers, one after the other. With `same_batch: false` at the top
level, they take turns instead, one batch each, so each one only sees a part of the data in an epoch.
Use that with `repeat` to train a discriminator several times on different batches. Without it,
`repeat` uses the same batch several times.

Validation only runs the pipeline and losses of the first optimizer, so put the one that matters
most first. `metrics` are also only computed for that one, in training too.

## Stages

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
adds `optimizers`, see [adversarial.yaml](../examples/recipes/configs/stage/adversarial.yaml).

A stage can also switch a config group, with `defaults: [{override /model: large}, _self_]`.

When a stage changes a `_target_`, for example to another optimizer, the arguments of the old
one are dropped. Set the ones to keep again.
