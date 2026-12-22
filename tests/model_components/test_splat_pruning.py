"""
Test the pruning score of splats
"""

import torch

from nerfstudio.model_components.splat_pruning import pixel_weights


def test_pixel_weights_composite_front_to_back_across_slices():
    """Two slices give the weights of compositing each pixel's Gaussians one after the other."""
    alphas = {0: [0.5, 0.999, 0.2], 3: [0.1, 0.3, 0.4]}
    expected = {}
    for pixel, values in alphas.items():
        left = 1.0
        for i, a in enumerate(values):
            expected[pixel, i] = a * left
            left *= 1 - a
        expected[pixel, "left"] = left

    first, left = pixel_weights(torch.tensor([0.5, 0.999, 0.1]), torch.tensor([0, 0, 3]), torch.ones(4))
    second, left = pixel_weights(torch.tensor([0.2, 0.3, 0.4]), torch.tensor([0, 3, 3]), left)

    torch.testing.assert_close(first, torch.tensor([expected[0, 0], expected[0, 1], expected[3, 0]]))
    torch.testing.assert_close(second, torch.tensor([expected[0, 2], expected[3, 1], expected[3, 2]]))
    torch.testing.assert_close(left, torch.tensor([expected[0, "left"], 1.0, 1.0, expected[3, "left"]]))


def test_pixel_weights_stay_exact_over_many_pixels():
    """The last pixel of a large image gets the same weights as the first."""
    n = 2_000_000
    alphas = torch.tensor([0.999, 0.5]).repeat(n)
    weights, _ = pixel_weights(alphas, torch.arange(n).repeat_interleave(2), torch.ones(n))
    torch.testing.assert_close(weights[-2:], weights[:2])
