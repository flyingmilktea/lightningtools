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

## Where checkpoints are saved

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

## Averaged weights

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

## torch.compile

`compile: true` compiles all modules in training, also as `compile=true` on the command line. Or
pick some of them, with arguments of `torch.compile`:

```yaml
compile:
  generator: {mode: reduce-overhead}
```

Only calls of the module itself are compiled, not other methods set with `fn`. Small models may not
get faster, so compare first. Exporting always uses the regular model.
