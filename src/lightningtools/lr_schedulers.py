import torch
from torch.optim.lr_scheduler import _LRScheduler


class NoamLR(_LRScheduler):
    """Learning rate schedule of the original transformer.

    Rises linearly to the learning rate of the optimizer over warmup_steps, then falls with
    the inverse square root of the step. Update it on every step, not every epoch.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int):
        self.warmup_steps = warmup_steps
        super().__init__(optimizer)

    def get_lr(self) -> list[float | torch.Tensor]:
        last_epoch = max(1, self.last_epoch)
        scale = self.warmup_steps**0.5 * min(
            last_epoch ** (-0.5), last_epoch * self.warmup_steps ** (-1.5)
        )
        return [base_lr * scale for base_lr in self.base_lrs]

    def state_dict(self):
        # without base_lrs, so that the learning rate can be changed when resuming
        return {
            key: value
            for key, value in self.__dict__.items()
            if key not in ["base_lrs", "optimizer"]
        }

    def load_state_dict(self, state_dict):
        self.__dict__.update(
            {k: v for k, v in state_dict.items() if k not in ["base_lrs", "optimizer"]}
        )
