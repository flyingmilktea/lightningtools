# Training

## Runs and checkpoints

Each run has a folder with its checkpoint, metrics and config, `outputs/<date>/<time>` by default.
Choose it on the command line:

```sh
lightning_trainer hydra.run.dir=runs/baseline   # saves runs/baseline/last.ckpt
```

Or give runs a name in the config:

```yaml
name: baseline
hydra: {run: {dir: "runs/${name}"}}
```

### Stopping and resuming

`last.ckpt` is saved after each epoch, on errors and on Ctrl-C (with lightning 2.5.3 or newer).
Continue with

```sh
lightning_trainer last_ckpt=path/to/last.ckpt resume=true trainer.max_epochs=7
```

`trainer.max_epochs` is the total, so 7 trains 2 more after a run of 5. `resume` restores the
optimizers, schedulers, callbacks, epoch and step. Without it, only the weights are loaded and
training starts again at epoch 0.

If the folder of a new run already has a checkpoint, such as after running the same command again,
it asks what to do:

```
runs/baseline already has a checkpoint of step 5000, saved 2026-12-31 10:15. Resume it? [y/n]
```

`y` continues from the newest checkpoint in the folder. `n` starts a new run in `runs/baseline-v1`,
and leaves the one that is there as it is. Jobs without a terminal need the answer in advance:

| | If there is a checkpoint | If there is none |
| --- | --- | --- |
| `resume=true` | Continues | Stops with an error |
| `resume=false` | Starts a new run | Starts |
| `resume=auto` | Continues | Starts, for jobs that restart by themselves |

It does not ask with `--multirun`.

### Choosing which checkpoints to save

Replace the default callback, for example to also keep the best one:

```yaml
trainer:
  callbacks:
    - _target_: lightning.pytorch.callbacks.ModelCheckpoint
      monitor: valid/loss
      filename: best
      save_last: true             # also the newest one, as last.ckpt
      save_on_exception: true     # also on errors and Ctrl-C
```

They are saved in `checkpoints` in the folder of the run, unless you set `dirpath`.

## Logs

### In the terminal

Two tables are printed before training: the parameters and FLOPs of each module, and what is going
to run. FLOPs are those of one training sample, without the backward pass. They stay 0 for
streaming and ray datasets, and with several GPUs. `enable_model_summary: false` in `trainer` turns
both tables off.

The progress bar shows the loss. Set `print_results: true` to also print a line with the results of
each validation.

### In files

Metrics are in `metrics.csv`. It starts again after resuming, and the one before it is kept as
`metrics-v1.csv`.

| Name | |
| --- | --- |
| `train/loss`, `valid/loss` | Total loss. Each loss and metric is logged next to it |
| `train/grad_norm` | Norm of the gradients at each step of the optimizer, before clipping |
| `train_generator/loss` | In training with several optimizers, each one has a section |

To log the learning rate, add `{_target_: lightning.pytorch.callbacks.LearningRateMonitor}` to
`callbacks` of the trainer. To log values from model code, see
[Extending](extending.md#reporting-from-model-code).

### Weights & Biases

```yaml
trainer:
  logger: {_target_: lightning.pytorch.loggers.WandbLogger, project: my-project, name: "${run_name:}"}
```

`${run_name:}` is the name of the run's folder, such as `baseline-v1`. The folder also keeps the id
of the run in wandb, so resuming in the same folder continues that run.

## Optimization

### Clipping gradients

`gradient_clip_val` limits the norm of the gradients. Look at `train/grad_norm` to choose it. Set
it in `trainer` for all optimizers, or for one of [several](config.md#several-optimizers):

```yaml
trainer: {gradient_clip_val: 10}
optimizers:
  discriminator: {gradient_clip_val: 1}
```

### Accumulating gradients

To train with a larger batch than fits in memory, average the gradients of several batches:

```yaml
trainer: {accumulate_grad_batches: 4}
```

It cannot be combined with [`repeat`](config.md#how-often-each-one-is-trained), unless optimizers
take turns. The batches left at the end of an epoch also make a step. `max_steps` and schedulers with
`scheduler_interval: step` count steps of the optimizer. Gradients since the last step are not saved
in checkpoints.

### Averaged weights

An exponential moving average of the weights often gives better samples from generative models.
It needs lightning 2.6 or newer:

```yaml
trainer:
  callbacks:
    - {_target_: lightning.pytorch.callbacks.EMAWeightAveraging, decay: 0.999}
```

Validation, `lightning_export` and fine-tuning then use the averaged weights. With several
optimizers, each one of them counts as a step of the average.

### torch.compile

`compile: true` compiles all modules in training. Or pick some, with arguments of `torch.compile`:

```yaml
compile:
  generator: {mode: reduce-overhead}
```

Methods set with `fn` are not compiled. Small models may not get faster, so compare first.
