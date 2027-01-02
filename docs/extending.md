# Extending

## Your own LightningModule

```yaml
lightning_module: {_target_: my_project.MyModule}
```

Inherit from `BaseLightningModule` to add things. Arguments of your own go next to `_target_`, all
other settings stay at the top level of the config.

Override `log_eval` to log samples. It is called for the first batch of each validation:

```python
class MyModule(BaseLightningModule):
    def log_eval(self, batch, model_output, inference_output):
        # inference only runs for the first sample of the batch
        reporter.report("generated", tag="audio", wav=inference_output["wav"][0])
        reporter.report("target", tag="audio", wav=batch["wav"][0])
```

### Changing the training step

The [hooks of Lightning](https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#hooks)
around the backward and the optimizer step work here too, although optimization is manual:

| Override | To change |
| --- | --- |
| `backward` | The backward, such as to scale the loss |
| `optimizer_zero_grad` | When gradients are cleared |
| `configure_gradient_clipping` | How gradients are clipped. Also called without `gradient_clip_val` |
| `optimizer_step` | Whether and how weights are updated |
| `lr_scheduler_step` | When the learning rate changes |

For example, to skip updates with gradients that are not finite:

```python
class MyModule(BaseLightningModule):
    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        optimizer_closure()  # sets the gradients
        params = [p for group in optimizer.param_groups for p in group["params"]]
        if all(p.grad.isfinite().all() for p in params if p.grad is not None):
            optimizer.step()
```

With several optimizers, they are called for each one. Unlike in Lightning, the forward and backward
have already run when `optimizer_step` is called, and the closure only sets the gradients.

## Reporting from model code

```python
from lightningtools import reporter

reporter.report("attention_entropy", entropy)
reporter.report("sample", tag="audio", wav=wav)  # after reporter.register("audio", fn)
```

In training, the name is used as it is. In validation, `sample` becomes `valid/sample`, and
`attention/entropy` becomes `valid_attention/entropy`.

It does nothing in deployment. For your own `Trainer` with a plain `LightningModule`, add
`lightningtools.ReporterCallback()` to its callbacks. Without lightning:

```python
from lightningtools import WandbWriter, reporter

with reporter.run(WandbWriter(), log_every=50) as run:
    for step, batch in enumerate(loader):
        run.set_step(step)
        loss = model(batch)
```
