"""Splatfacto with external priors: a monocular normal prior and a dense depth prior on the training views,
and pseudo-views from outside the capture (generated or repaired renders), each down-weighted.

Per-frame priors live in `<dir>/<image stem>.npz`, in the training images' own pinhole geometry (the frames
as the datamanager serves them, after any undistortion), at that resolution or an integer downscale of it;
they are resampled (nearest) to each render's size. A map of another aspect ratio is an error.

Normal prior (`normal_dir`): `normal` (H, W, 3) in the camera's OpenCV frame (x right, y down, z forward,
facing the camera), optional `confidence` (H, W) in [0, 1] (else `mask`, else 1). Compared with
SplatfactoModel.render_normals by L1 + (1 - cos) (DN-Splatter), weighted per pixel by the prior's confidence
times the rendered flatness of the Gaussians there (1 - s_min / s_mid, detached: the loss cannot shrink
its own gate), where the rendered opacity exceeds `normal_min_alpha`. Weight `normal_mult`, decaying
linearly to 0 at `normal_end`.

Depth prior (`depth_dir`): `depth` (H, W) z-depth in the scene's transforms.json units (0 = none) and
optional `confidence` (H, W). Relative L1 |z_render - z| / z against splatfacto's expected depth, weighted
by confidence where the rendered opacity exceeds `depth_min_alpha`; weight `depth_mult`, decaying linearly
to 0 at `depth_end`.

Pseudo-views (`pseudo_dir/cameras.json`, the scene's transforms.json convention: OpenGL c2w in the saved
transforms.json world, pinhole w, h, fl_x, fl_y, cx, cy at the top or per frame; frames with `file_path`
relative to pseudo_dir, optional `weight_path` (8-bit grey per-pixel weight) and `round`). Every
`pseudo_every`-th step from `pseudo_start` adds one pseudo-view's photometric loss, times `pseudo_mult`, to
that step's capture-view loss: every step still trains on a capture view, so real-image updates match a run
without pseudo-views, and the regularisers count once. `pseudo_renders` and `pseudo_weight_sum` in the
metrics record the effective pseudo supervision.
- Without `pseudo_refresh`, every frame whose image exists is active from the start (precomputed views).
- With `pseudo_refresh` (one step per round), at step refresh[r] the frames of round r are rendered into
  pseudo_dir/round<r>/renders, `pseudo_command` writes repaired frames of the same names into
  pseudo_dir/round<r>/fixed (empty command: the precomputed images at file_path are taken instead, so
  generated views pass the same consistency gate against the model at that step), and those join the
  active set (Difix3D+'s progressive loop). A repaired frame
  whose mean absolute change over confidently rendered pixels (opacity > 0.9) exceeds `pseudo_reject` is
  dropped as inconsistent. `pseudo_gate` > 0 keeps only pixels whose rendered opacity is below it; the gate
  multiplies any `weight_path` map.
"""

from __future__ import annotations

import json
import random
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Type

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from nerfstudio.cameras.cameras import Cameras, CameraType
from nerfstudio.pipelines.base_pipeline import VanillaPipeline, VanillaPipelineConfig
from nerfstudio.utils.rich_utils import CONSOLE


@dataclass
class PriorPipelineConfig(VanillaPipelineConfig):
    _target: Type = field(default_factory=lambda: PriorPipeline)
    normal_dir: Optional[Path] = None
    """Directory of per-frame monocular normals (<image stem>.npz), relative to the data directory unless
    absolute (so for every *_dir); None disables the prior."""
    normal_mult: float = 0.05
    """Normal prior weight at step 0."""
    normal_end: int = 15000
    """Step at which the normal prior's weight has decayed linearly to 0."""
    normal_min_alpha: float = 0.5
    """Rendered opacity a pixel needs for the normal prior to act on it."""
    depth_dir: Optional[Path] = None
    """Directory of per-frame dense depth (<image stem>.npz); None disables the prior."""
    depth_mult: float = 0.1
    """Depth prior weight at step 0."""
    depth_end: int = 15000
    """Step at which the depth prior's weight has decayed linearly to 0."""
    depth_min_alpha: float = 0.5
    """Rendered opacity a pixel needs for the depth prior to act on it."""
    pseudo_dir: Optional[Path] = None
    """Directory with cameras.json for pseudo-views; None disables them."""
    pseudo_mult: float = 0.25
    """Weight of a pseudo-view's photometric loss against a capture view's."""
    pseudo_every: int = 4
    """One step in this many adds a pseudo-view (when any is active)."""
    pseudo_start: int = 0
    """First step that may add a pseudo-view."""
    pseudo_refresh: Tuple[int, ...] = ()
    """Steps at which rounds 0, 1, ... are rendered and repaired; empty: precomputed images."""
    pseudo_command: str = ""
    """Shell command run on each round, formatted with {renders} and {out} (directories)."""
    pseudo_gate: float = 0.0
    """If > 0, pseudo-view pixels count only where the render's opacity is below this."""
    pseudo_reject: float = 0.08
    """Drop a repaired frame whose mean |repaired - render| over pixels rendered at opacity > 0.9 exceeds this."""


class PriorPipeline(VanillaPipeline):
    config: PriorPipelineConfig

    def __init__(self, config: PriorPipelineConfig, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        dm = self.datamanager
        outputs = dm.train_dataparser_outputs  # type: ignore[attr-defined]
        self._names = [Path(p).stem for p in outputs.image_filenames]
        self._sizes = [tuple(d["image"].shape[:2]) for d in dm.cached_train]  # type: ignore[attr-defined]
        self._scale = float(outputs.dataparser_scale)
        # Saved transforms.json world -> dataparser output world: the parser's dataparser_transform maps from
        # the original (COLMAP) world, i.e. it already contains applied_transform.
        T = torch.eye(4)
        T[:3] = outputs.dataparser_transform
        data = Path(dm.config.dataparser.data)  # type: ignore[attr-defined]
        meta = json.loads((data if data.suffix == ".json" else data / "transforms.json").read_text())
        A = torch.eye(4)
        if "applied_transform" in meta:
            A[:3] = torch.tensor(meta["applied_transform"], dtype=torch.float32)
        self._transform = T @ torch.linalg.inv(A)
        self._check_camera_path(meta, outputs)
        # relative prior/pseudo-view directories are relative to the data (the run dir on a pod)
        root = data.parent if data.suffix == ".json" else data
        for key in ("normal_dir", "depth_dir", "pseudo_dir"):
            path = getattr(config, key)
            if path is not None and not path.is_absolute():
                setattr(config, key, root / path)

        self.normals = self._load_priors(config.normal_dir, "normal") if config.normal_dir else []
        self.depths = self._load_priors(config.depth_dir, "depth") if config.depth_dir else []
        if self.depths:
            self.model.config.output_depth_during_training = True  # type: ignore[attr-defined]
        self.pseudo_frames: List[dict] = []
        self.pseudo_active: List[Tuple[Cameras, torch.Tensor, Optional[torch.Tensor]]] = []
        self.pseudo_renders = 0
        self.pseudo_weight_sum = 0.0
        if config.pseudo_dir is not None:
            pmeta = json.loads((config.pseudo_dir / "cameras.json").read_text())
            top = {k: v for k, v in pmeta.items() if k != "frames"}
            self.pseudo_frames = [{**top, **f} for f in pmeta["frames"]]
            if not config.pseudo_refresh:
                for f in self.pseudo_frames:
                    if (config.pseudo_dir / f["file_path"]).exists():
                        self._activate(f, config.pseudo_dir / f["file_path"], None)
                CONSOLE.log(f"pseudo-views: {len(self.pseudo_active)}/{len(self.pseudo_frames)} with images")
                assert self.pseudo_active, f"no pseudo-view images under {config.pseudo_dir}"

    def _check_camera_path(self, meta: dict, outputs) -> None:
        """A training camera sent through the pseudo-camera path must land on its dataparser pose."""
        by_name = {Path(f["file_path"]).stem: f for f in meta["frames"]}
        f = by_name[self._names[0]]
        frame = {**{k: v for k, v in meta.items() if k != "frames"}, **f}
        mine = self._camera(frame).camera_to_worlds[0]
        theirs = outputs.cameras.camera_to_worlds[0]
        err = float((mine - theirs).abs().max())
        assert err < 1e-4, f"pseudo-camera path is off by {err} on training frame {self._names[0]}"

    # dense priors
    def _load_priors(self, root: Path, key: str) -> List[Optional[torch.Tensor]]:
        maps: List[Optional[torch.Tensor]] = []
        for name, size in zip(self._names, self._sizes):
            path = root / f"{name}.npz"
            if not path.exists():
                maps.append(None)
                continue
            data = np.load(path)
            value = data[key].astype(np.float32)
            if value.ndim == 2:
                value = value[..., None]
            # the same pinhole camera at another resolution (integer downscale, nerfstudio's floor rounding)
            ph, pw = value.shape[:2]
            f = size[0] / ph
            assert abs(size[1] / pw - f) < 0.01 * f, f"{path}: {key} {value.shape[:2]} is not training image {size} scaled"
            if "confidence" in data:
                conf = data["confidence"].astype(np.float32)
            elif "mask" in data:
                conf = data["mask"].astype(np.float32)
            else:
                conf = np.ones((ph, pw), np.float32)
            valid = np.isfinite(value).all(-1) & (np.abs(value).sum(-1) > 0)
            conf = np.where(valid, conf, 0)
            if key == "depth":
                value = value * self._scale  # dataparser output units
            maps.append(torch.from_numpy(np.concatenate([np.nan_to_num(value), conf[..., None]], -1)).half())
        found = sum(m is not None for m in maps)
        CONSOLE.log(f"{key} prior: {found}/{len(maps)} training frames from {root}")
        assert found, f"no {key} maps in {root}"
        return maps

    def _at(self, prior: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """Prior at the render's size (the model trains at reduced resolution early on)."""
        prior = prior.to(self.device).float()
        if prior.shape[:2] != (H, W):
            prior = F.interpolate(prior.permute(2, 0, 1)[None], (H, W), mode="nearest")[0].permute(1, 2, 0)
        return prior

    def _normal_loss(self, camera: Cameras, idx: int, step: int) -> Optional[torch.Tensor]:
        weight = self.config.normal_mult * max(0.0, 1.0 - step / self.config.normal_end)
        if weight <= 0 or self.normals[idx] is None:
            return None
        normal, alpha, flat = self.model.render_normals(camera)  # type: ignore[attr-defined]
        prior = self._at(self.normals[idx], *normal.shape[:2])  # type: ignore[arg-type]
        target = F.normalize(prior[..., :3], dim=-1)
        w = prior[..., 3] * flat[..., 0] * (alpha[..., 0] > self.config.normal_min_alpha)
        if w.sum() <= 0:
            return None
        err = (normal - target).abs().sum(-1) + (1 - (normal * target).sum(-1))
        return weight * (w * err).sum() / w.sum()

    def _depth_loss(self, depth: torch.Tensor, alpha: torch.Tensor, idx: int, step: int) -> Optional[torch.Tensor]:
        weight = self.config.depth_mult * max(0.0, 1.0 - step / self.config.depth_end)
        if weight <= 0 or self.depths[idx] is None:
            return None
        prior = self._at(self.depths[idx], *depth.shape[:2])  # type: ignore[arg-type]
        z = prior[..., 0]
        w = prior[..., 1] * (z > 0) * (alpha[..., 0] > self.config.depth_min_alpha)
        if w.sum() <= 0:
            return None
        err = (depth[..., 0] - z).abs() / z.clamp_min(1e-6)
        return weight * (w * err).sum() / w.sum()

    # pseudo-views
    def _camera(self, f: dict) -> Cameras:
        c2w = self._transform @ torch.tensor(f["transform_matrix"], dtype=torch.float32)
        c2w[:3, 3] *= self._scale
        return Cameras(
            camera_to_worlds=c2w[None, :3],
            fx=float(f["fl_x"]),
            fy=float(f["fl_y"]),
            cx=float(f["cx"]),
            cy=float(f["cy"]),
            width=int(f["w"]),
            height=int(f["h"]),
            camera_type=CameraType.PERSPECTIVE,
        )

    def _activate(self, f: dict, image_path: Path, gate: Optional[torch.Tensor]) -> None:
        image = Image.open(image_path).convert("RGB")
        if image.size != (int(f["w"]), int(f["h"])):
            image = image.resize((int(f["w"]), int(f["h"])), Image.Resampling.BICUBIC)
        weight = gate
        if f.get("weight_path"):
            grey = Image.open(self.config.pseudo_dir / f["weight_path"]).convert("L")  # type: ignore[operator]
            w = torch.from_numpy(np.asarray(grey.resize(image.size), np.float32) / 255)[..., None]
            weight = w if weight is None else weight * w
        self.pseudo_active.append((self._camera(f), torch.from_numpy(np.asarray(image).copy()), weight))

    @torch.no_grad()
    def _refresh(self, round_: int) -> None:
        root: Path = self.config.pseudo_dir  # type: ignore[assignment]
        frames = [f for f in self.pseudo_frames if f.get("round", 0) == round_]
        renders, out = root / f"round{round_}" / "renders", root / f"round{round_}" / "fixed"
        renders.mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        self.model.eval()
        rendered = {}
        for f in frames:
            outputs = self.model.get_outputs_for_camera(self._camera(f).to(self.device))
            rgb = (outputs["rgb"].clamp(0, 1) * 255).byte().cpu()
            name = Path(f["file_path"]).with_suffix(".png").name
            Image.fromarray(rgb.numpy()).save(renders / name)
            rendered[name] = (rgb, outputs["accumulation"].cpu())
        self.model.train()
        torch.cuda.empty_cache()
        if self.config.pseudo_command:
            cmd = self.config.pseudo_command.format(renders=shlex.quote(str(renders)), out=shlex.quote(str(out)))
            CONSOLE.log(f"pseudo-view round {round_}: {len(frames)} renders -> {cmd}")
            subprocess.run(cmd, shell=True, check=True)
        else:  # precomputed (generated) images, gated against the current model like repaired ones
            frames = [f for f in frames if (root / f["file_path"]).exists()]  # rejected sequences have none
            for f in frames:
                image = Image.open(root / f["file_path"]).convert("RGB")
                image.save(out / Path(f["file_path"]).with_suffix(".png").name)
        log = []
        for f in frames:
            name = Path(f["file_path"]).with_suffix(".png").name
            rgb, alpha = rendered[name]
            fixed = torch.from_numpy(np.asarray(Image.open(out / name).convert("RGB").resize(rgb.shape[1::-1])))
            sure = alpha[..., 0] > 0.9
            change = float((fixed.float() - rgb.float()).abs().mean(-1)[sure].mean() / 255) if sure.any() else 0.0
            gate = (alpha < self.config.pseudo_gate).float() if self.config.pseudo_gate > 0 else None
            kept = change <= self.config.pseudo_reject
            if kept:
                self._activate(f, out / name, gate)
            weight = self.pseudo_active[-1][2] if kept else gate
            area = float(weight.mean()) if weight is not None else 1.0  # opacity gate times weight_path
            log.append({"frame": name, "change_on_opaque": change, "kept": kept, "supervised_area": area})
        (root / f"round{round_}" / "log.json").write_text(json.dumps(log, indent=1))
        CONSOLE.log(f"pseudo-view round {round_}: kept {sum(e['kept'] for e in log)}/{len(log)}, "
                    f"active {len(self.pseudo_active)}")

    def get_train_loss_dict(self, step: int):
        cfg = self.config
        for round_, at in enumerate(cfg.pseudo_refresh):
            if step == at:
                self._refresh(round_)
        camera, batch = self.datamanager.next_train(step)
        outputs = self._model(camera)
        metrics = self.model.get_metrics_dict(outputs, batch)
        loss_dict = self.model.get_loss_dict(outputs, batch, metrics)
        idx = int(batch["image_idx"])
        if self.normals:
            loss = self._normal_loss(camera, idx, step)  # type: ignore[arg-type]
            if loss is not None:
                loss_dict["normal_prior"] = loss
        if self.depths:
            loss = self._depth_loss(outputs["depth"], outputs["accumulation"], idx, step)
            if loss is not None:
                loss_dict["depth_prior"] = loss
        if self.pseudo_active and step >= cfg.pseudo_start and step % cfg.pseudo_every == 0:
            pcam, image, weight = random.choice(self.pseudo_active)
            pbatch: Dict[str, torch.Tensor] = {"image": image.to(self.device)}
            if weight is not None:
                pbatch["mask"] = weight.to(self.device)
            pout = self._model(pcam.to(self.device))
            ploss = self.model.get_loss_dict(pout, pbatch, {})["main_loss"]
            loss_dict["pseudo_loss"] = cfg.pseudo_mult * ploss
            self.pseudo_renders += 1
            self.pseudo_weight_sum += cfg.pseudo_mult * (float(weight.mean()) if weight is not None else 1.0)
            metrics["pseudo_psnr"] = self.model.psnr(pout["rgb"], self.model.get_gt_img(pbatch["image"]))  # type: ignore[attr-defined]
        if cfg.pseudo_dir is not None:
            metrics["pseudo_renders"] = self.pseudo_renders
            metrics["pseudo_weight_sum"] = self.pseudo_weight_sum
        return outputs, loss_dict, metrics
