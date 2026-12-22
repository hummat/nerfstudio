"""Coverage classes on a flat wall photographed head-on, where the answer is known."""

import torch

from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.model_components.coverage import (
    BARELY,
    COVERED,
    NEVER,
    CoverageRule,
    PhotoDepths,
    measure_coverage,
    supervision_weight,
)

SIZE = 32


def looking_down(*positions):
    """Cameras at the positions looking along -z (OpenGL identity) at the wall z = 0, 90 degrees wide."""
    c2w = torch.eye(4)[:3].repeat(len(positions), 1, 1)
    c2w[:, :, 3] = torch.tensor(positions)
    f = torch.full((len(positions), 1), SIZE / 2)
    size = torch.full((len(positions), 1), SIZE)
    return Cameras(c2w, f, f, f, f, width=size, height=size, camera_type=CameraType.PERSPECTIVE)


def wall(*heights):
    return torch.stack([torch.full((SIZE, SIZE), float(h)) for h in heights])


def label(photos, photo_depth, view=(0.0, 0.0, 2.0), depth=2.0, opacity=1.0):
    ones = torch.ones(SIZE, SIZE)
    maps = PhotoDepths(looking_down(*photos), photo_depth, torch.ones_like(photo_depth))
    return measure_coverage(looking_down(view), ones * depth, ones * opacity, maps, CoverageRule()).label


def test_two_photos_cover_one_barely_covers():
    near = [(0.1, 0.0, 2.0), (-0.1, 0.0, 2.0)]
    assert label(near, wall(2, 2))[8:24, 8:24].eq(COVERED).all()
    assert label(near[:1], wall(2))[8:24, 8:24].eq(BARELY).all()


def test_surface_outside_every_photo_is_never():
    assert label([(20.0, 0.0, 2.0), (21.0, 0.0, 2.0)], wall(2, 2)).eq(NEVER).all()


def test_surface_behind_something_in_the_photos_is_never():
    assert label([(0.1, 0.0, 2.0), (-0.1, 0.0, 2.0)], wall(1, 1)).eq(NEVER).all()


def test_opaque_haze_in_front_of_the_filmed_wall_is_never():
    # the view's splat is fully opaque at half the distance, where the photos looked straight through
    assert label([(0.1, 0.0, 2.0), (-0.1, 0.0, 2.0)], wall(2, 2), depth=1.0).eq(NEVER).all()


def test_transparent_pixels_are_never():
    assert label([(0.1, 0.0, 2.0), (-0.1, 0.0, 2.0)], wall(2, 2), opacity=0.2).eq(NEVER).all()


def test_repairs_do_not_supervise_covered_pixels_or_their_border():
    labels = torch.full((9, 9), NEVER, dtype=torch.uint8)
    labels[:, 0] = COVERED
    labels[:, 8] = BARELY
    weight = supervision_weight(labels, never=1.0, barely=0.3, margin=2)
    torch.testing.assert_close(weight[4], torch.tensor([0, 0, 0, 1, 1, 1, 1, 1, 0.3]))
