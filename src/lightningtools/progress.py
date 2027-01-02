"""Shows on the console whether training works."""

import sys
import time

import torch
from lightning.pytorch.callbacks import Callback, ModelSummary
from loguru import logger

from lightningtools.summary import print_run
from lightningtools.utils import count_batches

# names of values in training start with one of these, see log_section of the module
TRAIN_SECTIONS = ("train/", "train_")


class ConsoleResults(Callback):
    """Prints what is going to run, unless enable_model_summary of the trainer is off, and
    keeps the total loss in the progress bar. With print_results, also prints a line
    after validation, or after each epoch if there is no validation. BaseLightningModule
    adds it itself.
    """

    # seconds between updates of a loss, since reading it makes the GPU finish its work
    refresh_every = 0.5

    def __init__(self, print_results: bool = False):
        super().__init__()
        self.print_results = print_results
        self.last_update: dict[str, float] = {}
        self.trained = False

    def on_fit_start(self, trainer, pl_module):
        self.trained = False
        if trainer.is_global_zero and any(
            isinstance(callback, ModelSummary) for callback in trainer.callbacks
        ):
            print_run(pl_module, trainer)

    def on_fit_end(self, trainer, pl_module):
        if trainer.ckpt_path is not None and not self.trained:
            logger.warning(
                f"nothing was trained, the checkpoint already has {trainer.current_epoch} "
                f"epochs and {trainer.global_step} steps. max_epochs and max_steps of the "
                "trainer are totals, so raise them to continue."
            )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.trained = True
        if not trainer.is_global_zero or trainer.progress_bar_callback is None:
            return
        # subclasses can return something else from training_step, or nothing
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        if not torch.is_tensor(loss) or loss.numel() != 1:
            return
        name = pl_module.name_of_loss(batch_idx)
        now = time.monotonic()
        # the last loss of each optimizer stays visible after the epoch
        turns = len(pl_module.optimizer_order)
        is_last = trainer.num_training_batches - batch_idx <= turns
        age = now - self.last_update.get(name, -self.refresh_every)
        if age < self.refresh_every and not is_last:
            return
        self.last_update[name] = now
        # not with self.log, which reads the value on every step
        trainer.progress_bar_metrics[name] = loss.item()

    def on_validation_end(self, trainer, pl_module):
        # validate() prints a table by itself
        if trainer.state.fn == "fit" and not trainer.sanity_checking:
            self.show(trainer, pl_module, "valid/")

    def on_train_epoch_end(self, trainer, pl_module):
        if not trainer.enable_validation:
            self.show(trainer, pl_module, TRAIN_SECTIONS)

    def show(self, trainer, pl_module, prefix):
        metrics = {
            name: value
            for name, value in trainer.callback_metrics.items()
            if name.startswith(prefix)
        }
        if not self.print_results or not metrics or not trainer.is_global_zero:
            return
        results = ", ".join(f"{k} {float(v):.4g}" for k, v in metrics.items())
        message = (
            f"epoch {trainer.current_epoch}, step {count_batches(trainer)}: {results}"
        )
        self.write(message, pl_module)

    def write(self, message, pl_module):
        bar = pl_module.trainer.progress_bar_callback
        if bar is not None and sys.stderr.isatty():
            # anything else would be printed into the bar
            pl_module.print(message)
        else:
            logger.info(message)
