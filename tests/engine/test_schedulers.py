"""
Test the learning rate schedulers
"""

import pytest
import torch

from nerfstudio.engine.schedulers import CosineDecaySchedulerConfig, ExponentialDecaySchedulerConfig


@pytest.mark.parametrize("max_steps", [4, 2])
@pytest.mark.parametrize(
    "config",
    [
        lambda max_steps: ExponentialDecaySchedulerConfig(lr_final=0.01, warmup_steps=4, max_steps=max_steps),
        lambda max_steps: CosineDecaySchedulerConfig(learning_rate_alpha=0.1, warm_up_end=4, max_steps=max_steps),
    ],
)
def test_run_no_longer_than_the_warmup_ends_at_the_final_rate(config, max_steps):
    """mini-mesh sets max_steps to the run's length, which can leave no steps to decay over."""
    optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=0.1)
    scheduler = config(max_steps).setup().get_scheduler(optimizer, 0.1)
    for _ in range(6):
        optimizer.step()
        scheduler.step()
    assert scheduler.get_last_lr()[0] == pytest.approx(0.01)
