# Config

How to connect models, losses and optimizers. The [README](../README.md) has the basics.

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

- Methods can share modules, settings and state.
- Any function works, `build` is only a habit to have one file for each model.
- The name in `model`, here `speaker_encoder`, stands for all its modules in `params` and
  `compile`. To swap the model, only change its `_target_` to one with the same methods.
- Weights have the names in `modules`, such as `resnet.weight`. Two models cannot use the same one,
  so to use a function twice, let it take a name as an argument. A `copy.deepcopy` of its modules
  does not work, since the methods still use the original ones.
- For a copy that is not trained, return it in `modules` after `requires_grad_(False)`, see
  [target_network.py](../examples/recipes/target_network.py).
- Only modules are moved to the GPU. Move other tensors in the method, with `table.to(x.device)`.

The same works for a model of another library:

```python
def build(path):
    llm = AutoModelForCausalLM.from_pretrained(path)

    def predict(tokens):
        return {"logits": llm(input_ids=tokens).logits}

    return {"modules": {"llm": llm}, "methods": {"predict": predict}}
```

`fn` can also be a method of an ordinary module, such as `encode` of a codec.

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
| `train_only` | Skip it outside of training, such as augmentation. Return it under the name of its input, so that the next nodes also work without it |
| `freeze` | Run it without gradients |
| `start_step` | Skip it before this [step](#steps) |
| `cond` | Skip it if false |
| `sampler` | Function that calls the module in a loop, see [Deployment](deployment.md) |
| `overwrite` | Do not warn when it replaces a value that it does not take as input |

### Inference

`pipeline` runs in training and validation. `inference` is what gets exported, and is a list of
nodes too. With one optimizer, leave it out to use `pipeline`. With several, it is needed to export:

```yaml
inference:
  - {module: encoder, inputs: {x: image}, output: latent}
  - {module: decoder, inputs: {x: latent}, output: reconstruction}
```

## Losses and metrics

Each entry is the path of a function, or a dictionary with these options:

| Option | |
| --- | --- |
| `fn` | Path of the function |
| `inputs` | `{argument: name of the value}`, for those with different names |
| `output` | Name in the logs, instead of that of the entry |
| `scale` | Multiply the loss with this |
| `start_step` | Leave the loss out before this [step](#steps) |
| `train_only` | Leave the loss out of validation |
| `val_only` | Leave the loss out of training |

Losses are added up. `metrics` only take the first three options, and are only logged.

Use `train_only` for adversarial losses, so that `valid/loss` can pick the best checkpoint. To give
a loss another weight in validation, add it twice:

```yaml
loss:
  adv: {fn: my_project.adversarial_loss, scale: 0.1, train_only: true}
  mel: {fn: my_project.mel_loss, scale: 90, train_only: true}
  mel_val: {fn: my_project.mel_loss, scale: 20, val_only: true, output: mel}   # logged as valid/mel
```

## Several optimizers

Use `optimizers` instead of `optimizer`, with an entry for each, such as in
[gan.yaml](../examples/recipes/configs/gan.yaml):

| Option of each entry | |
| --- | --- |
| `params` | Names in `model` that it trains |
| `pipeline`, `loss`, `optimizer`, `scheduler` | Same as at the top level with one optimizer. Each pipeline is complete, including any augmentation |
| `gradient_clip_val` | Limit for its gradients, instead of the one in `trainer`. 0 for no limit |
| `repeat` | How often it runs in a row, 1 by default |

Validation and `metrics` only use the first optimizer, so put the one that matters most first.

### How often each one is trained

Every batch is used by all optimizers, one after the other. Change that with `repeat`, and with
`same_batch` at the top level. For a generator and a discriminator with `repeat: 5`:

| `same_batch` | What happens |
| --- | --- |
| `true`, the default | Each batch trains the generator once, then the discriminator 5 times |
| `false` | They take turns. One batch trains the generator, and the next 5 train the discriminator |

Both can have a `repeat`, for any ratio. When they take turns, each one only sees a part of the
data in an epoch.

## Steps

A step is one training batch, counted from 0 over all epochs. That goes for `start_step`, the logs,
and `step`, which every function can take as an argument.

`max_steps` and the step in names of checkpoints count updates instead, as in Lightning. That is a
different number with several optimizers or
[`accumulate_grad_batches`](training.md#accumulating-gradients).

The pipeline of an optimizer does not run in training until one of its losses reaches `start_step`.

## Config groups

To choose between models on the command line, such as `model=large`, put each one in a file in
`configs/model`. If it also sets the pipeline, start the file with `# @package _global_`, so that
everything in it goes to the top level of the config:

```yaml
# @package _global_
model: {encoder: {_target_: my_project.Encoder, size: 512}}
pipeline:
  - {module: encoder, inputs: {x: image}, output: logits}
```

Set the default in `config.yaml` with `defaults: [{model: large}, _self_]`. See
[Hydra](https://hydra.cc/docs/tutorials/basic/your_first_app/config_groups/) for more.

## Stages

Use stages to train in several runs, such as pretraining and then fine-tuning. Each is a file in
`configs/stage` with only what is different from the main config:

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

This is a new run, so steps and epochs start at 0 again.

Dictionaries are merged, lists are replaced, and `null` removes an entry. To go from one
optimizer to several, a stage therefore sets `optimizer`, `pipeline` and `loss` to `null` and
adds `optimizers`, see [adversarial.yaml](../examples/recipes/configs/stage/adversarial.yaml).

A stage can also switch a [config group](#config-groups), with
`defaults: [{override /model: large}, _self_]`.

When a stage changes a `_target_`, for example to another optimizer, the arguments of the old
one are dropped. Set the ones to keep again.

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
