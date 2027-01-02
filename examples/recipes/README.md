# Recipes

One small config for each use case, to copy from. The models are tiny and the data is synthetic,
so they show how to write the config, not how to get good results. For real data, see the
[MNIST example](../mnist).

| Config | Use case |
| --- | --- |
| [chain.yaml](configs/chain.yaml) | Several modules in a row |
| [target_network.yaml](configs/target_network.yaml) | A model with several methods, in [target_network.py](target_network.py) |
| [data_nodes.yaml](configs/data_nodes.yaml) | Loading data in several steps, in [tones.py](tones.py) |
| [scheduler.yaml](configs/scheduler.yaml) | Learning rate with warmup |
| [flow_matching.yaml](configs/flow_matching.yaml) | Training on noisy data, generating in many steps |
| [language_model.yaml](configs/language_model.yaml) | Generating token by token |
| [gan.yaml](configs/gan.yaml) | Two optimizers |
| [vocoder.yaml](configs/vocoder.yaml), [stage/adversarial.yaml](configs/stage/adversarial.yaml) | Two stages, the second one adds a discriminator |

The other models, losses and data are in [models.py](models.py). Run a recipe from this folder, which
needs no GPU or download and takes a few seconds:

```sh
uv run lightning_trainer --config-name gan hydra.run.dir=outputs/gan
uv run lightning_export --config-name gan last_ckpt=outputs/gan/last.ckpt export.dir=export/gan
```

For two stages, the second run starts from the weights of the first:

```sh
uv run lightning_trainer --config-name vocoder hydra.run.dir=outputs/vocoder
uv run lightning_trainer --config-name vocoder stage=adversarial \
    last_ckpt=outputs/vocoder/last.ckpt
```
