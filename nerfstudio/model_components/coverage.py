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
How well the photos of a capture show what a view shows: covered, barely covered or never seen, per pixel.

The view's depth gives the surface point behind each pixel. A photo shows that point if it projects into the photo and
the photo's own rendered depth ends there. Opacity plays no part in telling the classes apart: haze in front of a
surface can be opaque, but no photo's depth ends in it, so it counts as never seen.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Int, UInt8
from torch import Tensor

from nerfstudio.cameras.cameras import Cameras

COVERED, BARELY, NEVER = 0, 1, 2


@dataclass(frozen=True)
class CoverageRule:
    """When a surface point counts as covered. The defaults hold for every scene."""

    depth_tolerance: float = 0.03
    """Relative difference allowed between a point's distance from a photo and the photo's depth there."""
    min_opacity: float = 0.5
    """Below this opacity a render shows no surface, in the view as in the photos."""
    max_stretch: float = 3.0
    """A photo shows a point well if one photo pixel covers at most this many view pixels along the surface."""
    max_incidence: float = 75.0
    """A photo shows a point well if it looks at the surface at most this many degrees off its normal."""
    min_photos: int = 2
    """Photos that have to show a point well for it to be covered."""


@dataclass
class PhotoDepths:
    """The photos of a capture with the scene's rendered depth from each."""

    cameras: Cameras
    """Cameras of the photos at their full resolution, which decides how finely they sample a surface."""
    depth: Float[Tensor, "photos height width"]
    """Distance along the optical axis, at any resolution of the same aspect ratio."""
    opacity: Float[Tensor, "photos height width"]


@dataclass
class Coverage:
    """What the photos know about each pixel of one view."""

    label: UInt8[Tensor, "height width"]
    """COVERED, BARELY or NEVER."""
    photos: Int[Tensor, "height width"]
    """Photos that show the surface point."""
    good_photos: Int[Tensor, "height width"]
    """Photos that show it well."""
    angle: Float[Tensor, "height width"]
    """Smallest angle at the surface point between this view and a photo that shows it, in degrees (inf: none)."""
    incidence: Float[Tensor, "height width"]
    """Smallest angle between the surface normal and a photo that shows it, in degrees (inf: none)."""
    stretch: Float[Tensor, "height width"]
    """View pixels along the surface under one pixel of the photo that resolves it best (inf: none)."""
    shares: Float[Tensor, "photos"]
    """Share of the view's pixels that each photo shows, to pick reference photos for the view."""


def _intrinsics(camera: Cameras) -> tuple[float, float, float, float, int, int]:
    return (
        float(camera.fx),
        float(camera.fy),
        float(camera.cx),
        float(camera.cy),
        int(camera.width),
        int(camera.height),
    )


def surface_points(camera: Cameras, depth: Float[Tensor, "h w"]) -> Float[Tensor, "h w 3"]:
    """World-space points at DEPTH along the optical axis behind each pixel of the depth map."""
    fx, fy, cx, cy, width, height = _intrinsics(camera)
    h, w = depth.shape
    v, u = torch.meshgrid(
        (torch.arange(h, device=depth.device) + 0.5) * height / h,
        (torch.arange(w, device=depth.device) + 0.5) * width / w,
        indexing="ij",
    )
    rays = torch.stack([(u - cx) / fx, -(v - cy) / fy, -torch.ones_like(u)], -1)
    c2w = camera.camera_to_worlds.reshape(3, 4).to(depth)
    return (rays * depth[..., None]) @ c2w[:, :3].T + c2w[:, 3]


def surface_normals(
    points: Float[Tensor, "h w 3"], centre: Float[Tensor, "3"], step: int = 2
) -> Float[Tensor, "h w 3"]:
    """Unit normals of the surface through POINTS, turned towards CENTRE, from differences over STEP pixels."""
    p = F.pad(points.permute(2, 0, 1)[None], (step, step, step, step), mode="replicate")[0]
    du = p[:, step:-step, 2 * step :] - p[:, step:-step, : -2 * step]
    dv = p[:, 2 * step :, step:-step] - p[:, : -2 * step, step:-step]
    normals = F.normalize(torch.linalg.cross(du, dv, dim=0).permute(1, 2, 0), dim=-1)
    return torch.where(((centre - points) * normals).sum(-1, keepdim=True) < 0, -normals, normals)


def _smooth(depth: Float[Tensor, "h w"], size: int = 5) -> Float[Tensor, "h w"]:
    """Median over a window: splat depth is speckled inside surfaces."""
    r = size // 2
    windows = F.pad(depth[None, None], (r, r, r, r), mode="replicate").unfold(2, size, 1).unfold(3, size, 1)
    return windows.reshape(*depth.shape, -1).median(-1).values


@torch.no_grad()
def measure_coverage(
    camera: Cameras,
    depth: Float[Tensor, "h w"],
    opacity: Float[Tensor, "h w"],
    photos: PhotoDepths,
    rule: CoverageRule = CoverageRule(),
) -> Coverage:
    """How well PHOTOS show each pixel of the view from CAMERA.

    Args:
        camera: the view, at the resolution it is meant to be looked at
        depth: its rendered depth along the optical axis, at any resolution of the same aspect ratio
        opacity: its rendered opacity
        photos: the photos the scene was trained on, on the same device as depth
        rule: thresholds
    """
    centre = camera.camera_to_worlds.reshape(3, 4)[:, 3].to(depth)
    points = surface_points(camera, depth)
    normals = surface_normals(surface_points(camera, _smooth(depth)), centre)
    surface: Bool[Tensor, "h w"] = (opacity >= rule.min_opacity) & (depth > 0)

    def footprint(cam: Cameras, z: Tensor, cosine: Tensor) -> Tensor:
        return z / (float(cam.fx) * cosine.clamp_min(0.02))

    def cosine_from(origin: Tensor) -> tuple[Tensor, Tensor]:
        ray = F.normalize(origin - points, dim=-1)
        return ray, (ray * normals).sum(-1)

    view_ray, view_cosine = cosine_from(centre)
    view_footprint = footprint(camera, depth, view_cosine)

    count = torch.zeros_like(depth, dtype=torch.int32)
    good = torch.zeros_like(count)
    angle, incidence, stretch = (torch.full_like(depth, torch.inf) for _ in range(3))
    shares = torch.zeros(len(photos.depth), device=depth.device)
    h, w = photos.depth.shape[1:]
    for i in range(len(photos.depth)):
        photo = photos.cameras[i : i + 1]
        fx, fy, cx, cy, width, height = _intrinsics(photo)
        c2w = photo.camera_to_worlds.reshape(3, 4).to(depth)
        local = (points - c2w[:, 3]) @ c2w[:, :3]
        z = -local[..., 2]
        front = z.clamp_min(1e-6)
        x = ((fx * local[..., 0] / front + cx) / width * w).floor()
        y = ((-fy * local[..., 1] / front + cy) / height * h).floor()
        inside = surface & (z > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y = x.clamp(0, w - 1).long(), y.clamp(0, h - 1).long()
        seen = (
            inside
            & (photos.opacity[i][y, x] >= rule.min_opacity)
            & ((photos.depth[i][y, x] - z).abs() < rule.depth_tolerance * z)
        )
        ray, cosine = cosine_from(c2w[:, 3])
        off_normal = torch.rad2deg(torch.arccos(cosine.clamp(0, 1)))
        pixels = footprint(photo, z, cosine) / view_footprint
        shares[i] = seen.float().mean()
        count += seen
        good += seen & (off_normal <= rule.max_incidence) & (pixels <= rule.max_stretch)
        off_view = torch.rad2deg(torch.arccos((ray * view_ray).sum(-1).clamp(-1, 1)))
        for best, value in ((angle, off_view), (incidence, off_normal), (stretch, pixels)):
            torch.minimum(best, torch.where(seen, value, torch.inf), out=best)

    label = torch.full_like(count, NEVER, dtype=torch.uint8)
    label[count > 0] = BARELY
    label[good >= rule.min_photos] = COVERED
    return Coverage(label, count, good, angle, incidence, stretch, shares)


def supervision_weight(
    label: UInt8[Tensor, "h w"], never: float = 1.0, barely: float = 0.3, margin: int = 2
) -> Float[Tensor, "h w"]:
    """Per-pixel weight of a repaired picture in training: NEVER for pixels no photo shows, BARELY for poorly shown
    ones, 0 for covered ones, which only the photos may supervise. Covered regions grow by MARGIN pixels first, so a
    repaired pixel at their border cannot pull at them."""
    covered = (label == COVERED).float()[None, None]
    near_covered = F.max_pool2d(covered, 2 * margin + 1, 1, margin)[0, 0] > 0
    weight = torch.where(label == NEVER, never, barely)
    return torch.where(near_covered, 0.0, weight)
