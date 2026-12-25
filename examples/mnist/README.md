# Getting started: MNIST

Trains a small CNN to about 98% accuracy, in less than a minute on a GPU.

| File | What it has |
| --- | --- |
| [configs/config.yaml](configs/config.yaml) | Model, loss, optimizer, data and trainer |
| [mnist.py](mnist.py) | Scaling of the images, and the accuracy |
| [predict.py](predict.py) | Runs the exported model |

Run everything from this folder.

## Train

```sh
uv run --group examples lightning_trainer
```

Results are in `outputs/<date>/<time>/`: metrics in `metrics.csv`,
and the checkpoint in `last.ckpt`. Any value in the config can be changed from the command
line, for example `trainer.max_epochs=1` or `optimizer.lr=0.01`.

## Continue training

```sh
uv run --group examples lightning_trainer \
    last_ckpt=outputs/<date>/<time>/last.ckpt load_optimizer=true trainer.max_epochs=5
```

## Fine-tune

[configs/stage/finetune.yaml](configs/stage/finetune.yaml) only has what is different from
the main config. This starts from the weights of a checkpoint, with a new optimizer:

```sh
uv run --group examples lightning_trainer stage=finetune \
    last_ckpt=outputs/<date>/<time>/last.ckpt
```

## Export and predict

This writes the model to `export/`, which runs without the config or any training code.

```sh
uv run --group examples lightning_export last_ckpt=outputs/<date>/<time>/last.ckpt
uv run --group examples python predict.py export
```
