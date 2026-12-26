# Extending

## Your own LightningModule

```yaml
lightning_module: {_target_: my_project.MyModule}
```

Inherit from `BaseLightningModule` to add things such as `log_eval`, and keep the rest of the
config as it is. Arguments of your own go next to `_target_`.

## Reporting from model code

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
