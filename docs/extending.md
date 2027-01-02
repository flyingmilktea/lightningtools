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

### Changing the training step

The [hooks of Lightning](https://lightning.ai/docs/pytorch/stable/common/lightning_module.html#hooks)
around the backward and the optimizer step work here too, although optimization is manual. That
includes those that Lightning only calls with automatic optimization:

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
have already run when `optimizer_step` is called, and the closure only sets the gradients. Callbacks
can use `on_before_zero_grad`, `on_before_backward`, `on_after_backward` and
`on_before_optimizer_step`.

### Settings in one place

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

In training, the name is used as it is. In validation, `sample` becomes `valid/sample`, next to
`valid/loss`. A name with a section of its own, such as `attention/entropy`, becomes
`valid_attention/entropy`. In testing it is `test` instead of `valid`. Names that already have the
split stay as they are, such as `val_loss`.

It does nothing in deployment. For your own `Trainer` with a plain `LightningModule`, add
`lightningtools.ReporterCallback()` to its callbacks. Without lightning:

```python
from lightningtools import WandbWriter, reporter

with reporter.run(WandbWriter(), log_every=50) as run:
    for step, batch in enumerate(loader):
        run.set_step(step)
        loss = model(batch)
```
