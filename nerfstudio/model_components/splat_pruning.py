"""
Which Gaussians a trained splat can lose: RadSplat's importance score (https://arxiv.org/abs/2403.13806, eq. 10), the
largest share of any training pixel's colour that comes from the Gaussian.
"""

from typing import Any, Dict, Tuple

import torch
from torch import Tensor


def pixel_weights(alphas: Tensor, pixels: Tensor, transmittance: Tensor) -> Tuple[Tensor, Tensor]:
    """Alpha compositing of one front-to-back slice of the Gaussians in front of each pixel.

    Args:
        alphas: Opacity of each Gaussian at its pixel. [M]
        pixels: Pixel of each entry; a pixel's entries are neighbours, nearest first. [M]
        transmittance: Light each pixel still lets through to this slice. [P]

    Returns:
        Each entry's share of its pixel's colour [M], and the light left behind the slice [P].
    """
    # The running sum crosses all pixels, up to 1e8 entries: float32 would lose the single terms.
    log_through = torch.log1p(-alphas.double())
    after = torch.cumsum(log_through, 0)
    before = after - log_through
    hit, counts = torch.unique_consecutive(pixels, return_counts=True)
    ends = torch.cumsum(counts, 0)
    start = before[ends - counts]
    weights = alphas * transmittance[pixels] * (before - start.repeat_interleave(counts)).exp().to(alphas.dtype)
    left = transmittance.clone()
    left[hit] *= (after[ends - 1] - start).exp().to(left.dtype)
    return weights, left


@torch.no_grad()
def max_pixel_weight(info: Dict[str, Any]) -> Tensor:
    """Largest share of any pixel's colour that each Gaussian has in one render.

    Args:
        info: What gsplat's rasterization(..., packed=False) returned beside the image, for one camera.

    Returns:
        One score per Gaussian, in [0, 1]. [N]
    """
    from gsplat.cuda._wrapper import rasterize_to_indices_in_range

    means2d, conics, opacities = info["means2d"], info["conics"], info["opacities"]
    height, width, tile = info["height"], info["width"], info["tile_size"]
    ends = torch.cat([info["isect_offsets"].flatten(), info["isect_offsets"].new_tensor([len(info["flatten_ids"])])])
    batches = -(-int((ends[1:] - ends[:-1]).max()) // tile**2)
    scores = means2d.new_zeros(means2d.shape[1])
    left = means2d.new_ones(height * width)
    for batch in range(batches):  # each covers tile**2 Gaussians per tile, which bounds the memory
        # gsplat leaves out the Gaussian that takes a pixel's transmittance below 1e-4, although it can still hold up
        # to 0.1 of the colour. It uses the values passed here for that test only, so scaling them moves the cut.
        gaussians, pixels, _ = rasterize_to_indices_in_range(
            batch,
            batch + 1,
            100 * left.view(1, height, width),
            means2d,
            conics,
            opacities,
            width,
            height,
            tile,
            info["isect_offsets"],
            info["flatten_ids"],
        )
        if len(gaussians) == 0:
            continue
        dx = pixels % width + 0.5 - means2d[0, gaussians, 0]
        dy = pixels // width + 0.5 - means2d[0, gaussians, 1]
        a, b, c = conics[0, gaussians].unbind(-1)
        alphas = (opacities[0, gaussians] * torch.exp(-0.5 * (a * dx**2 + c * dy**2) - b * dx * dy)).clamp_max(0.999)
        weights, left = pixel_weights(alphas, pixels, left)
        scores.scatter_reduce_(0, gaussians, weights, "amax")
    return scores
