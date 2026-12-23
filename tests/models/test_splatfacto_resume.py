"""Resuming a splatfacto training from a checkpoint."""

import copy

import pytest
import torch

from nerfstudio.configs.method_configs import method_configs
from nerfstudio.data.scene_box import SceneBox
from nerfstudio.engine.optimizers import Optimizers
from nerfstudio.models.splatfacto import SplatfactoModel


def build(num_gaussians: int, **options) -> SplatfactoModel:
    config = copy.deepcopy(method_configs["splatfacto-mcmc"].pipeline.model)
    config.random_init, config.num_random = True, num_gaussians
    for name, value in options.items():
        setattr(config, name, value)
    return config.setup(scene_box=SceneBox(aabb=torch.tensor([[-1.0] * 3, [1.0] * 3])), num_train_data=3)


def optimizers_for(model: SplatfactoModel) -> Optimizers:
    return Optimizers(method_configs["splatfacto-mcmc"].optimizers, model.get_param_groups())


def train_step(model: SplatfactoModel, optimizers: Optimizers) -> None:
    optimizers.zero_grad_all()
    torch.stack([p.sum() for p in model.gauss_params.values()]).sum().backward()
    optimizers.optimizer_step_all()


def test_resumed_gaussians_stay_in_their_optimizers():
    # A checkpoint with more Gaussians than the seed points, as densification leaves it.
    trained = build(30)
    trained_optimizers = optimizers_for(trained)
    train_step(trained, trained_optimizers)
    checkpoint = copy.deepcopy(trained.state_dict())
    optimizer_states = {k: copy.deepcopy(v.state_dict()) for k, v in trained_optimizers.optimizers.items()}

    # The trainer creates the optimizers first and loads the checkpoint afterwards.
    model = build(10)
    optimizers = optimizers_for(model)
    model.load_state_dict(checkpoint)
    optimizers.load_optimizers(optimizer_states)

    # The densification strategy indexes the parameters and their Adam moments through the optimizers.
    for name, param in model.gauss_params.items():
        assert optimizers.optimizers[name].param_groups[0]["params"][0] is param
        assert optimizers.optimizers[name].state[param]["exp_avg"].shape == param.shape
    loaded = model.means.detach().clone()
    train_step(model, optimizers)
    assert not torch.equal(model.means, loaded), "the optimizer does not update the loaded Gaussians"


@pytest.mark.parametrize("option", ["use_ppisp", "use_calibration_warp"])
@pytest.mark.parametrize("trained_with", [True, False])
def test_checkpoint_and_correction_option_must_agree(option: str, trained_with: bool):
    checkpoint = build(10, **{option: trained_with}).state_dict()

    with pytest.raises(ValueError, match=option.replace("_", "-")):
        build(10, **{option: not trained_with}).load_state_dict(checkpoint)
