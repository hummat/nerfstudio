"""
Test the per-image calibration warp
"""

import torch

from nerfstudio.model_components.calibration_warp import CalibrationWarp

WIDTH, HEIGHT, FOCAL = 128, 72, 90.0
K = torch.tensor([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1]])


def rotated_viewmat() -> torch.Tensor:
    viewmat = torch.eye(4)
    viewmat[:3, :3] = torch.linalg.qr(torch.tensor([[0.8, 0.3, -0.5], [-0.2, 0.9, 0.4], [0.6, -0.1, 0.7]]))[0]
    viewmat[:3, 3] = torch.tensor([0.1, -0.3, 0.2])
    return viewmat


def points_in_view(viewmat: torch.Tensor, n: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(0)
    xy = torch.rand(n, 2, generator=generator) * torch.tensor([WIDTH, HEIGHT])
    depth = 1 + 4 * torch.rand(n, 1, generator=generator)
    cam = torch.cat([(xy - K[:2, 2]) / FOCAL, torch.ones(n, 1)], -1) * depth
    return (cam - viewmat[:3, 3]) @ viewmat[:3, :3]


def project(points: torch.Tensor, viewmat: torch.Tensor, intrinsics: torch.Tensor = K) -> torch.Tensor:
    cam = (points @ viewmat[:3, :3].T + viewmat[:3, 3]) @ intrinsics.T
    return cam[:, :2] / cam[:, 2:]


def test_zero_warp_changes_nothing():
    viewmat = rotated_viewmat()
    points = torch.randn(1000, 3)  # in front of and behind the camera
    assert torch.equal(CalibrationWarp(2).displace(1, points, viewmat, K, WIDTH, HEIGHT), points)


def test_displacement_is_angular_and_per_image():
    """The same grid moves a projection by the same fraction of the focal length at every resolution, only for its
    own image, and never touches points behind the camera."""
    warp = CalibrationWarp(2)
    with torch.no_grad():
        warp.grids[1, 0], warp.grids[1, 1] = 10.0, -5.0
    viewmat = rotated_viewmat()
    points = points_in_view(viewmat, 100)
    for scale in (1.0, 0.25):
        intrinsics = torch.diag(torch.tensor([scale, scale, 1.0])) @ K
        moved = warp.displace(1, points, viewmat, intrinsics, int(WIDTH * scale), int(HEIGHT * scale))
        shift = project(moved, viewmat, intrinsics) - project(points, viewmat, intrinsics)
        expected = FOCAL * scale * torch.tensor([0.010, -0.005])
        torch.testing.assert_close(shift, expected.expand_as(shift), atol=1e-3, rtol=0)
    assert torch.equal(warp.displace(0, points, viewmat, K, WIDTH, HEIGHT), points)

    center = -viewmat[:3, :3].T @ viewmat[:3, 3]
    behind = 2 * center - points
    assert torch.equal(warp.displace(1, behind, viewmat, K, WIDTH, HEIGHT), behind)


def test_recovers_planted_warp_from_photometric_loss():
    """Rolling shutter plus a bend, planted into a picture of blobs, comes back from the image difference alone."""
    viewmat = rotated_viewmat()
    points = points_in_view(viewmat, 250)
    colors = torch.rand(250, generator=torch.Generator().manual_seed(1))
    ys, xs = torch.meshgrid(torch.arange(HEIGHT) + 0.5, torch.arange(WIDTH) + 0.5, indexing="ij")
    pixels = torch.stack([xs, ys], -1).reshape(-1, 2)

    def render(uv: torch.Tensor) -> torch.Tensor:
        return torch.exp(-torch.cdist(pixels, uv).square() / (2 * 2.0**2)) @ colors

    uv = project(points, viewmat)
    x, y = (uv / torch.tensor([WIDTH, HEIGHT])).T
    planted = torch.stack([2.0 * (y - 0.5) + 0.5, 1.2 * torch.cos(3 * x) * y], -1)  # pixels
    photo = render(uv + planted)

    warp = CalibrationWarp(1)
    optimizer = torch.optim.Adam(warp.parameters(), lr=0.8, eps=1e-15)  # 0.07 px at this focal length
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.97)
    for _ in range(100):
        optimizer.zero_grad()
        moved = project(warp.displace(0, points, viewmat, K, WIDTH, HEIGHT), viewmat)
        loss = (render(moved) - photo).abs().mean() + warp.regularization(0, 1e-6, 1e-5)
        loss.backward()
        optimizer.step()
        scheduler.step()
    fitted = project(warp.displace(0, points, viewmat, K, WIDTH, HEIGHT), viewmat).detach() - uv
    error = (fitted - planted).square().sum(-1).mean().sqrt()
    assert planted.square().sum(-1).mean().sqrt() > 0.7
    assert error < 0.1


def test_gradients_follow_the_projection():
    """Camera and Gaussian positions get the derivative of where the warped points land, at every depth."""
    viewmat = rotated_viewmat().double()
    points = points_in_view(rotated_viewmat(), 20).double()
    intrinsics = K.double()

    def uv(warp: CalibrationWarp, params: torch.Tensor) -> torch.Tensor:
        """params: a shift of the points, then the camera's rotation and translation."""
        a, b, c = params[3:6]
        o = params.new_zeros(())
        twist = torch.stack([o, -c, b, params[6], c, o, -a, params[7], -b, a, o, params[8], o, o, o, o]).view(4, 4)
        pose = torch.linalg.matrix_exp(twist) @ viewmat
        moved = warp.displace(0, points + params[:3], pose, intrinsics, WIDTH, HEIGHT)
        return project(moved, pose, intrinsics)

    y, x = torch.meshgrid(torch.linspace(-1, 1, 9), torch.linspace(-1, 1, 9), indexing="ij")
    constant = torch.full((2, 9, 9), 5.0)
    smooth = 5.0 * torch.stack([torch.sin(2 * x) + y, torch.cos(2 * y) * x])
    # The smooth grid's error is what the detached grid coordinates leave out: below 2 % of the derivative.
    for grid, rtol in ((constant, 1e-6), (smooth, 0.02)):
        warp = CalibrationWarp(1).double()
        with torch.no_grad():
            warp.grids[0] = grid
        zero = torch.zeros(9, dtype=torch.float64)
        analytic = torch.autograd.functional.jacobian(lambda p: uv(warp, p), zero)
        steps = 1e-6 * torch.eye(9, dtype=torch.float64)
        numeric = torch.stack([(uv(warp, h) - uv(warp, -h)) / 2e-6 for h in steps], -1)
        torch.testing.assert_close(analytic, numeric, atol=rtol * numeric.abs().max().item(), rtol=0)


def drift_fields(extent_x: float, extent_y: float) -> torch.Tensor:
    """Shift right, shift down, roll and zoom on a 9 x 9 grid over an image of this shape."""
    y, x = torch.meshgrid(torch.linspace(-extent_y, extent_y, 9), torch.linspace(-extent_x, extent_x, 9), indexing="ij")
    one, zero = torch.ones_like(x), torch.zeros_like(x)
    return torch.stack([one, zero, zero, one, -y, x, x, y]).view(4, 2, 9, 9)


def render_once(warp: CalibrationWarp, image_idx: int, width: int, height: int) -> None:
    warp.displace(image_idx, torch.zeros(1, 3), torch.eye(4), K, width, height)


def test_remove_drift_fits_one_drift_across_image_shapes():
    """Landscape and portrait photos that drift together lose exactly that, whichever was rendered last."""
    warp = CalibrationWarp(2)
    render_once(warp, 0, WIDTH, HEIGHT)
    render_once(warp, 1, HEIGHT, WIDTH)
    amount = torch.tensor([0.3, -0.4, 0.2, 0.1])[:, None, None, None]
    with torch.no_grad():
        warp.grids[0] = (amount * drift_fields(1.0, HEIGHT / WIDTH)).sum(0)
        warp.grids[1] = (amount * drift_fields(HEIGHT / WIDTH, 1.0)).sum(0)
    warp.remove_drift()
    assert warp.grids.abs().max() < 1e-5


def test_remove_drift_takes_only_the_common_shift_roll_and_zoom():
    aspect = HEIGHT / WIDTH
    y, x = torch.meshgrid(torch.linspace(-aspect, aspect, 9), torch.linspace(-1, 1, 9), indexing="ij")
    zero = torch.zeros_like(x)
    drift = torch.stack([0.3 - 0.2 * y + 0.1 * x, -0.4 + 0.2 * x + 0.1 * y])
    shared = torch.stack([x * (x**2 + y**2), y * (x**2 + y**2)])  # lens residue, which contains some zoom
    per_image = torch.randn(4, 2, 9, 9, generator=torch.Generator().manual_seed(0))
    per_image -= per_image.mean(0)

    warp = CalibrationWarp(4)
    render_once(warp, 0, WIDTH, HEIGHT)
    with torch.no_grad():
        warp.grids.copy_(per_image + shared + drift)
    warp.remove_drift()
    left = warp.grids.detach() - per_image
    zoom = (shared * torch.stack([x, y])).sum() / (x**2 + y**2).sum()
    expected = shared - zoom * torch.stack([x, y])
    torch.testing.assert_close(left, expected.expand_as(left), atol=1e-5, rtol=0)

    with torch.no_grad():
        warp.grids.copy_(torch.stack([y, zero]).expand_as(warp.grids))  # the skew of a steady pan is half a roll
    warp.remove_drift()
    assert warp.grids.abs().max() > 0.1


def test_regularization_leaves_linear_warps_unbent():
    warp = CalibrationWarp(1, (5, 9))
    with torch.no_grad():
        warp.grids[0, 0] = torch.linspace(-1, 1, 9)[:, None]  # a rolling shutter's shear
    assert warp.regularization(0, 0.0, 1.0) < 1e-10
    assert warp.regularization(0, 1.0, 0.0) > 0
