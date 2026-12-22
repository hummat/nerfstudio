"""Files of the Gaussians that are being trained, and the reasons why there is none."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from nerfstudio.engine.live_preview import Budget
from nerfstudio.engine.live_snapshots import FAINTEST, KEPT, NO_TIME, Snapshots


class Case:
    def __init__(self, folder: Path, every: int, count: int = 5) -> None:
        shapes = {"means": 3, "scales": 3, "quats": 4, "features_dc": 3, "features_rest": 45, "opacities": 1}
        self.gaussians = torch.nn.ParameterDict({name: torch.randn(count, size) for name, size in shapes.items()})
        self.gaussians["opacities"].data.fill_(1.0)
        self.budget = Budget(train_share=0.9)
        self.made: list[tuple[int, int, Path]] = []
        self.skipped: list[tuple[int, str]] = []
        self.snapshots = Snapshots(
            self.gaussians,
            folder,
            self.budget,
            every,
            lambda *made: self.made.append(made),
            lambda *skipped: self.skipped.append(skipped),
        )

    def step(self, step: int, asked: bool = False, budget: float = 0.1) -> None:
        self.budget.left = budget
        self.snapshots.after_step(step, asked)

    def finish(self) -> None:
        if self.snapshots._work:
            self.snapshots._work[1].exception(timeout=10)


def test_a_snapshot_is_a_splat_file_of_what_is_visible(tmp_path: Path) -> None:
    case = Case(tmp_path / "snapshots", every=0)
    case.gaussians["opacities"].data[1] = FAINTEST - 1
    case.gaussians["means"].data[2, 0] = float("nan")
    case.step(6)
    case.step(7, asked=True)
    case.snapshots.close()
    ((step, place, path),) = case.made
    assert (step, place) == (7, 0) and not case.skipped
    header, body = path.read_bytes().split(b"end_header\n")
    assert b"element vertex 3\n" in header
    names = [line.split()[-1].decode() for line in header.splitlines() if line.startswith(b"property float")]
    values = dict(zip(names, np.frombuffer(body, "<f4").reshape(3, -1).T))
    seen = [0, 3, 4]
    assert np.array_equal(values["x"], case.gaussians["means"].detach().numpy()[seen, 0])
    assert np.array_equal(values["f_dc_2"], case.gaussians["features_dc"].detach().numpy()[seen, 2])
    assert np.array_equal(values["rot_3"], case.gaussians["quats"].detach().numpy()[seen, 3])


def test_snapshots_wait_for_the_budget_and_say_what_is_left_out(tmp_path: Path) -> None:
    case = Case(tmp_path, every=2)
    case.step(2, budget=-1.0)
    case.step(3, budget=-1.0)
    case.step(4, budget=-1.0)
    assert not case.made and case.skipped == [(4, NO_TIME)]
    case.step(5)
    case.finish()
    case.step(6, budget=-1.0)
    case.snapshots.close()
    assert [step for step, _, _ in case.made] == [5]
    assert case.skipped[1] == (6, "training ended before there was time for it")


def test_gaussians_that_show_nothing_make_no_file(tmp_path: Path) -> None:
    case = Case(tmp_path, every=0)
    case.gaussians["opacities"].data.fill_(-9.0)
    case.step(1, asked=True)
    case.snapshots.close()
    assert not case.made and case.skipped == [(1, "no Gaussian is visible yet")]


def test_only_the_newest_files_are_kept(tmp_path: Path) -> None:
    case = Case(tmp_path, every=1)
    for step in range(1, KEPT + 3):
        case.step(step)
        case.finish()
    case.snapshots.close()
    assert len(case.made) == KEPT + 2 and [place for _, place, _ in case.made][-2:] == [0, 1]
    assert sorted(path.name for path in tmp_path.iterdir()) == [f"{n:06d}.ply" for n in range(3, KEPT + 3)]


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)
