# Copyright 2022 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Per-image calibration correction: a small smooth warp per training image, fitted along with the scene.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor, nn


class CalibrationWarp(nn.Module):
    """Where each training photo shows the scene, relative to its calibrated pinhole camera.

    Absorbs what one pose and one set of intrinsics cannot express: rolling shutter, video stabilisation, focus
    breathing, lens residue and small pose errors. Every image has a coarse grid of control points over its area,
    each holding a displacement in milliradians (1e-3 of the focal length), so a warp means the same at every
    training resolution. The displacement moves the projected Gaussian centres, not pixels: neither the photo nor
    the render is resampled, and masks and other per-pixel supervision stay aligned with the photo.

    Args:
        num_images: number of training images
        grid_shape: control points along the image's width and height
    """

    def __init__(self, num_images: int, grid_shape: Tuple[int, int] = (9, 9)) -> None:
        super().__init__()
        width, height = grid_shape
        assert width >= 3 and height >= 3, "the smoothness prior needs three control points per axis"
        self.grids = nn.Parameter(torch.zeros(num_images, 2, height, width))
        # each image's width and height over its longer side, noted as the images are rendered
        self.extents: Optional[Tensor] = None

    def offsets(self, image_idx: int, xy: Float[Tensor, "n 2"]) -> Float[Tensor, "n 2"]:
        """Displacements in units of the focal length.

        Args:
            image_idx: index of the training image
            xy: positions in the image, (0, 0) its top left and (1, 1) its bottom right corner; positions outside
                take the displacement of the nearest border point
        """
        grid = self.grids[image_idx][None]
        sampled = F.grid_sample(grid, xy[None, None] * 2 - 1, padding_mode="border", align_corners=True)
        return 1e-3 * sampled[0, :, 0].T

    def displace(
        self,
        image_idx: int,
        means: Float[Tensor, "n 3"],
        viewmat: Float[Tensor, "4 4"],
        K: Float[Tensor, "3 3"],
        width: int,
        height: int,
    ) -> Float[Tensor, "n 3"]:
        """Moves world-space points parallel to the image plane so that they project where the photo shows them.

        Args:
            image_idx: index of the training image
            means: points in world space
            viewmat: world to camera (OpenCV axes)
            K: intrinsics at the resolution width x height
        """
        extent = self.grids.new_tensor([width, height]) / max(width, height)
        if self.extents is None:
            self.extents = extent.repeat(len(self.grids), 1)  # until rendered, an image counts as shaped like this one
        self.extents[image_idx] = extent

        R = viewmat[:3, :3]
        cam = means @ R.T + viewmat[:3, 3]
        depth = cam[:, 2:].clamp_min(0.0)  # points behind the camera stay where they are
        # The grid coordinates carry no gradient: a smooth grid changes little as a point moves.
        with torch.no_grad():
            pixels = (cam / depth.clamp_min(1e-6)) @ K.T
            xy = pixels[:, :2] / pixels.new_tensor([width, height])
            xy = torch.where(depth > 0, xy, 0.0)
        return means + (depth * self.offsets(image_idx, xy)) @ R[:2]

    def regularization(self, image_idx: int, zero_mult: float, smooth_mult: float) -> Tensor:
        """Mean squared displacement plus mean squared second difference of one image's grid, in milliradians."""
        grid = self.grids[image_idx]
        bend = grid.diff(n=2, dim=-1).square().mean() + grid.diff(n=2, dim=-2).square().mean()
        return zero_mult * grid.square().mean() + smooth_mult * bend

    @torch.no_grad()
    def remove_drift(self) -> None:
        """Removes the shift, roll and zoom that all images' warps have in common, by least squares. The scene can
        absorb these by moving, turning or growing, so left in, they would carry the splat away from the frame of
        the given cameras. Any other common part (lens residue, the skew of a steady pan) is a real correction.

        One amount of each is fitted over all images, each in the shape it was last rendered in by `displace`.
        Portrait and landscape photos of one camera share their longer side, so the amounts mean the same in both.
        """
        if self.extents is None:  # nothing rendered yet
            return
        height, width = self.grids.shape[-2:]
        y, x = torch.meshgrid(
            torch.linspace(-1, 1, height, device=self.grids.device),
            torch.linspace(-1, 1, width, device=self.grids.device),
            indexing="ij",
        )
        x = x * self.extents[:, 0, None, None]
        y = y * self.extents[:, 1, None, None]
        one, zero = torch.ones_like(x), torch.zeros_like(x)
        # per image: shift right, shift down, roll, zoom; mutually orthogonal
        basis = torch.stack([one, zero, zero, one, -y, x, x, y], 1).unflatten(1, (4, 2))
        amount = (basis * self.grids[:, None]).sum((0, 2, 3, 4)) / basis.square().sum((0, 2, 3, 4))
        self.grids -= (amount[:, None, None, None] * basis).sum(1)
