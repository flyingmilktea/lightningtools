# Extending

## Your own LightningModule

```yaml
lightning_module: {_target_: my_project.MyModule}
```

Inherit from `BaseLightningModule` to add things, and keep the rest of the config as it is.
Arguments of your own go next to `_target_`.

Override `log_eval` to log samples. It is called for the first batch of each validation:

```python
class MyModule(BaseLightningModule):
    def log_eval(self, batch, model_output, inference_output):
        # inference only runs for the first sample of the batch
        reporter.report("generated", tag="audio", wav=inference_output["wav"][0])
        reporter.report("target", tag="audio", wav=batch["wav"][0])
```

Instead of the top level, the settings of the module can also all be in `lightning_module`. That is
useful if they refer to config groups of your project:

```yaml
lightning_module:
  _target_: my_project.MyModule
  model: ${networks.modules}
  pipeline: ${networks.pipeline}
  loss: ${losses}
  optimizer: {_target_: torch.optim.AdamW, lr: 1e-3}
```

Pick one of the two. With `model` in `lightning_module`, settings of the module at the top level
are ignored with a warning, unless something refers to them as above. This also applies to the
command line, so use `lightning_module.print_results=true`.

## Reporting from model code

```python
from lightningtools import reporter

reporter.report("attention_entropy", entropy)
reporter.report("sample", tag="audio", wav=wav)  # after reporter.register("audio", fn)
```

In validation and testing, `val_` or `test_` is added in front of the name, unless it already
has it, or is grouped by the split as in `valid/loss`.

It does nothing in deployment. For your own `Trainer` with a plain `LightningModule`, add
`lightningtools.ReporterCallback()` to its callbacks. Without lightning:

```python
from lightningtools import WandbWriter, reporter

with reporter.run(WandbWriter(), log_every=50) as run:
    for step, batch in enumerate(loader):
        run.set_step(step)
        loss = model(batch)
```
