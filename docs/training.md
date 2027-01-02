# Training

## Console output

The progress bar shows the loss. Set `print_results: true`, also as `print_results=true` on the
command line, to print a line with the results of each validation.

## Summary before training

Two tables are printed before training. The first has the parameters and FLOPs of each module,
and the second what is going to run. FLOPs are those of one training sample, without the backward pass. They stay 0 for streaming and ray datasets, and with several
GPUs.

`enable_model_summary: false` in `trainer` turns both off.

## Learning rate in the logs

To log the learning rate, add
`{_target_: lightning.pytorch.callbacks.LearningRateMonitor}` to `callbacks` of the trainer.

## Stopping and resuming

`last.ckpt` is saved after each epoch, on errors and on Ctrl-C (with lightning 2.5.3 or newer).
Continue with

```sh
lightning_trainer last_ckpt=path/to/last.ckpt resume=true trainer.max_epochs=7
```

`trainer.max_epochs` is the total, so 7 trains 2 more after a run of 5. `resume`
restores the optimizers, schedulers, callbacks, epoch and step. Without it, only the weights are
loaded and training starts again at epoch 0.

If you set your own `ModelCheckpoint` in the callbacks, add `save_on_exception: true` to it.

### Naming runs

Give runs a name by using it for the output folder:

```yaml
name: baseline
hydra: {run: {dir: "runs/${name}"}}
```

When the folder already has a checkpoint, such as after running the same command again, it asks
what to do:

```
runs/baseline already has a checkpoint of step 5000, saved 2026-12-31 10:15. Resume it? [y/n]
```

`y` continues from the newest checkpoint in the folder. `n` starts a new run in `runs/baseline-v1`,
so the one that is already there does not change. To skip the question, set `resume=true` or
`resume=false` on the command line. One of them is needed without a terminal, such as in a job of a
cluster, where it stops instead of waiting for an answer. It does not ask with `--multirun`.

`metrics.csv` starts again after resuming, the one before it is kept as `metrics-v1.csv`.

To log to Weights & Biases instead:

```yaml
trainer:
  logger: {_target_: lightning.pytorch.loggers.WandbLogger, project: my-project, name: "${run_name:}"}
```

`${run_name:}` is the name of the output folder, so `baseline-v1` for a new run next to `baseline`.
The folder also keeps the id of the run in wandb, which continues the same one after resuming.

## Where checkpoints are saved

Set the folder of the whole run, with its checkpoint, metrics and config:

```sh
lightning_trainer hydra.run.dir=runs/exp1   # saves runs/exp1/last.ckpt
```

If there already is a checkpoint in it, it [asks whether to resume](#naming-runs). The last line of
the output has the path. To choose where and which checkpoints are saved, replace the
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

## Accumulating gradients

To train with a larger batch than fits in memory, average the gradients of several batches before
each step of the optimizer:

```yaml
trainer: {accumulate_grad_batches: 4}
```

An epoch ends with a step, even if fewer batches are left. The gradient is then still divided by 4,
same as in Lightning. With several optimizers, each one counts its own batches.

`max_steps`, schedulers with `scheduler_interval: step` and `every_n_train_steps` of
`ModelCheckpoint` count steps of the optimizer. `val_check_interval`, `log_every_n_steps` and the
step in the logs count batches. Gradients since the last step are not saved in checkpoints.

## Gradient norms

`train/grad_norm` is logged at each step of the optimizer, before clipping. With several
optimizers, each one has its own, such as `train_generator/grad_norm`. Use it to
choose `gradient_clip_val`, which limits the norm. Set it in `trainer` for all optimizers, or in
an entry of [`optimizers`](config.md#several-optimizers) for one of them:

```yaml
trainer: {gradient_clip_val: 10}
optimizers:
  discriminator: {gradient_clip_val: 1}
```

## Averaged weights

An exponential moving average of the weights often gives better samples from generative models.
It needs lightning 2.6 or newer:

```yaml
trainer:
  callbacks:
    - {_target_: lightning.pytorch.callbacks.EMAWeightAveraging, decay: 0.999}
```

Validation, `lightning_export` and fine-tuning then use the averaged weights, and resuming
continues with the regular ones. With several optimizers, each one of them counts as a step
of the average.

## torch.compile

`compile: true` compiles all modules in training, also as `compile=true` on the command line. Or
pick some of them, with arguments of `torch.compile`:

```yaml
compile:
  generator: {mode: reduce-overhead}
```

Only calls of the module itself are compiled, not other methods set with `fn`. Small models may not
get faster, so compare first. Exporting always uses the regular model.
