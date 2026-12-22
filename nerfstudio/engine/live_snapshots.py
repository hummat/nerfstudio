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

"""The Gaussians that are being trained, for mini-mesh's browser viewer.

The training thread copies them within the budget that it shares with the preview; another thread writes the file,
which has the names of `ns-export gaussian-splat` but only the colours that do not depend on the view. A snapshot
that has to be left out is reported with the reason."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import Tensor

from nerfstudio.engine.live_preview import Budget

KEPT = 10  # files per attempt
FAINTEST = -5.5373  # logit(1/255): below that nothing is drawn
NO_TIME = "the snapshot before it was still in the works"


class Snapshots:
    """The GAUSSIANS (splatfacto's `gauss_params`) in FOLDER, every EVERY steps (0: only when asked for). MADE and
    SKIPPED are told how each snapshot went."""

    def __init__(
        self,
        gaussians: torch.nn.ParameterDict,
        folder: Path,
        budget: Budget,
        every: int,
        made: Callable[[int, int, Path], None],
        skipped: Callable[[int, str], None],
    ) -> None:
        self.gaussians, self.folder, self.budget, self.every = gaussians, folder, budget, every
        self.made, self.skipped = made, skipped
        self.due: int | None = None  # the step whose snapshot waits for the budget
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="live-snapshots")
        self._work: tuple[int, Future[None]] | None = None
        self._count = 0

    def after_step(self, step: int, asked: bool) -> None:
        """Take a snapshot when one is due or ASKED for and the budget allows it."""
        self._collect()
        if asked or (self.every and step > 0 and step % self.every == 0):
            if self.due is not None or self._work is not None:
                self.skipped(step, NO_TIME)
            else:
                self.due = step
        if self.due is not None and self.budget.left > 0:
            self.due = None
            copy = {name: values.detach().cpu() for name, values in self.gaussians.items()}
            self._work = step, self._writer.submit(_write, copy, self._path(step))
            self.budget.settle()  # before a preview asks for what is left

    def close(self) -> None:
        """Wait for the file that is in the works."""
        if self.due is not None:
            self.skipped(self.due, "training ended before there was time for it")
        self._writer.shutdown()
        self._collect()

    def _path(self, step: int) -> Path:
        return self.folder / f"{step:06d}.ply"

    def _collect(self) -> None:
        """Report the file in the works if it is done, and delete the one whose place it takes."""
        if self._work is None or not self._work[1].done():
            return
        (step, future), self._work = self._work, None
        error = future.exception()
        if error is not None:
            self.skipped(step, str(error))
            return
        self.made(step, self._count % KEPT, self._path(step))
        self._count += 1
        for old in sorted(self.folder.glob("*.ply"), key=lambda path: path.stat().st_mtime)[:-KEPT]:
            old.unlink()


def _write(gaussians: dict[str, Tensor], path: Path) -> None:
    """The visible GAUSSIANS as PATH."""
    columns = {
        ("x", "y", "z"): gaussians["means"],
        ("f_dc_0", "f_dc_1", "f_dc_2"): gaussians["features_dc"],
        ("opacity",): gaussians["opacities"],
        ("scale_0", "scale_1", "scale_2"): gaussians["scales"],
        ("rot_0", "rot_1", "rot_2", "rot_3"): gaussians["quats"],
    }
    table = torch.cat(list(columns.values()), dim=-1).numpy().astype("<f4")
    table = table[np.isfinite(table).all(axis=-1) & (gaussians["opacities"][:, 0].numpy() >= FAINTEST)]
    if len(table) == 0:
        raise ValueError("no Gaussian is visible yet")
    names = [name for group in columns for name in group]
    header = ["ply", "format binary_little_endian 1.0", "comment Vertical Axis: z", f"element vertex {len(table)}"]
    header += [*(f"property float {name}" for name in names), "end_header"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.write(("\n".join(header) + "\n").encode())
        table.tofile(file)
