# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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
#
# Modified for nerfstudio: PyTorch only, one camera, no controller, and wrapped in the inverse response curve.

"""
Per-photo exposure and white balance, and per-camera vignetting and response curve, for photos whose brightness
changes from one to the next. From "PPISP: Physically-Plausible Compensation and Control of Photometric Variations
in Radiance Field Reconstruction" (https://arxiv.org/abs/2601.18336, https://github.com/nv-tlabs/ppisp).

PPISP trains a linear scene and applies the learned response curve f to every render, so its splats need f in the
viewer. Here a photo is f(ISP(f^-1(render))) instead. With no exposure, colour and vignetting correction this is the
render itself whatever f is, so the plain splats show the scene at the photos' average (log) exposure and white balance.
One f is shared by all photos, so differences between several cameras are not modelled.
"""

import torch
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor, nn

# Latent to chromaticity offsets of the four control points of the white balance (blue, red, green, grey), scaled so
# that one learning rate suits all eight.
_COLOR_SCALE = torch.block_diag(
    torch.tensor([[0.0480542, -0.0043631], [-0.0043631, 0.0481283]]),
    torch.tensor([[0.0580570, -0.0179872], [-0.0179872, 0.0431061]]),
    torch.tensor([[0.0433336, -0.0180537], [-0.0180537, 0.0580500]]),
    torch.tensor([[0.0128369, -0.0034654], [-0.0034654, 0.0128158]]),
)
_CONTROL_POINTS = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0 / 3.0, 1.0 / 3.0]])
_CONTROL_INVERSE = torch.tensor([[-1.0, -1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def _power(base: Tensor, exponent: Tensor) -> Tensor:
    """base ** exponent, with value and gradients 0 next to 0, where the slope can be infinite."""
    return torch.where(base > 1e-6, base.clamp_min(1e-6) ** exponent, 0.0)


class PPISP(nn.Module):
    """Turns a render into what the camera made of it for one training photo.

    Args:
        num_images: number of training photos
    """

    color_scale: Tensor

    def __init__(self, num_images: int):
        super().__init__()
        self.exposure = nn.Parameter(torch.zeros(num_images))
        """stops, per photo"""
        self.color = nn.Parameter(torch.zeros(num_images, 8))
        """white balance latents, per photo"""
        self.vignetting = nn.Parameter(torch.zeros(3, 5))
        """per channel: optical centre x, y, and the falloff's factors of r^2, r^4, r^6"""
        inverse_softplus = torch.log(torch.expm1(torch.tensor([0.7, 0.7, 0.9])))
        self.response = nn.Parameter(torch.cat([inverse_softplus, torch.zeros(1)]).repeat(3, 1))
        """per channel, unconstrained: exponents of toe, shoulder and gamma, and where toe and shoulder meet"""
        self.register_buffer("color_scale", _COLOR_SCALE.clone(), persistent=False)

    def _curve(self) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Toe, shoulder, gamma, meeting point and its value before gamma; identity at the start."""
        toe, shoulder, gamma = (F.softplus(self.response[:, :3]) + self.response.new_tensor([0.3, 0.3, 0.1])).unbind(-1)
        center = torch.sigmoid(self.response[:, 3])
        return toe, shoulder, gamma, center, shoulder * center / torch.lerp(toe, shoulder, center)

    def apply_response(self, x: Float[Tensor, "*bs 3"]) -> Float[Tensor, "*bs 3"]:
        """Scene light to photo values."""
        toe, shoulder, gamma, center, middle = self._curve()
        x = x.clamp(0.0, 1.0)
        low = middle * _power(x / center, toe)
        high = 1.0 - (1.0 - middle) * _power((1.0 - x) / (1.0 - center), shoulder)
        return _power(torch.where(x <= center, low, high), gamma)

    def invert_response(self, y: Float[Tensor, "*bs 3"]) -> Float[Tensor, "*bs 3"]:
        """Photo values to scene light. Values above 1 are kept: a darker photo may show what the average one clips."""
        toe, shoulder, gamma, center, middle = self._curve()
        x = _power(y.clamp(0.0, 1.0), 1.0 / gamma)
        low = center * _power(x / middle, 1.0 / toe)
        high = 1.0 - (1.0 - center) * _power((1.0 - x) / (1.0 - middle), 1.0 / shoulder)
        return torch.where(y > 1.0, y, torch.where(x <= middle, low, high))

    def _falloff(self, H: int, W: int) -> Float[Tensor, "H W 3"]:
        v, u = torch.meshgrid(
            torch.arange(H, device=self.vignetting.device) + 0.5 - H / 2,
            torch.arange(W, device=self.vignetting.device) + 0.5 - W / 2,
            indexing="ij",
        )
        uv = torch.stack([u, v], dim=-1)[..., None, :] / max(H, W)
        r2 = ((uv - self.vignetting[:, :2]) ** 2).sum(-1)
        a, b, c = self.vignetting[:, 2:].unbind(-1)
        return (1.0 + r2 * (a + r2 * (b + r2 * c))).clamp(0.0, 1.0)

    def _homography(self, image_idx: int) -> Float[Tensor, "3 3"]:
        """Of (red, green, red + green + blue), taking the four control chromaticities to their corrected places."""
        points = _CONTROL_POINTS.to(self.color) + (self.color[image_idx] @ self.color_scale).view(4, 2)
        target = F.pad(points, (0, 1), value=1.0)
        corners, grey = target[:3].T, target[3]
        weights = torch.linalg.solve(corners, grey)  # times the grey point's own weights, which are all 1/3
        H = corners @ torch.diag(weights) @ _CONTROL_INVERSE.to(self.color)
        return H / H[2, 2]

    def forward(self, rgb: Float[Tensor, "H W 3"], image_idx: int) -> Float[Tensor, "H W 3"]:
        """The render RGB as training photo IMAGE_IDX shows it."""
        x = self.invert_response(rgb) * 2.0 ** self.exposure[image_idx] * self._falloff(*rgb.shape[:2])
        total = x.sum(-1, keepdim=True)
        mapped = torch.cat([x[..., :2], total], dim=-1) @ self._homography(image_idx).T
        red_green = mapped[..., :2] * (total / (mapped[..., 2:] + 1e-5))
        return self.apply_response(torch.cat([red_green, total - red_green.sum(-1, keepdim=True)], dim=-1))

    def regularization_loss(self) -> Tensor:
        """Keeps the average exposure and white balance at zero, which fixes what the plain splats show, and the
        vignetting and the response curve plausible. Weights as in PPISP."""

        def near_zero(x: Tensor, beta: float) -> Tensor:
            return F.smooth_l1_loss(x, torch.zeros_like(x), beta=beta)

        return (
            near_zero(self.exposure.mean(), 0.1)
            + near_zero((self.color @ self.color_scale).mean(0), 0.005)
            + 0.02 * (self.vignetting[:, :2] ** 2).sum(-1).mean()
            + 0.01 * F.relu(self.vignetting[:, 2:]).mean()
            + 0.1 * self.vignetting.var(0, unbiased=False).mean()
            + 0.1 * self.response.var(0, unbiased=False).mean()
        )
