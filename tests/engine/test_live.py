"""What a training reports to mini-mesh's browser viewer, and that reporting does not change the training."""

from __future__ import annotations

import copy
import json
import random
import time
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from nerfstudio.configs.base_config import LiveConfig
from nerfstudio.configs.method_configs import method_configs
from nerfstudio.data.datamanagers.base_datamanager import VanillaDataManagerConfig
from nerfstudio.data.dataparsers.blender_dataparser import BlenderDataParserConfig
from nerfstudio.engine.live import LiveHook
from nerfstudio.engine.trainer import Trainer, TrainerConfig
from nerfstudio.utils import writer

STEPS = 24


@pytest.fixture(autouse=True)
def _no_writers_left(monkeypatch: pytest.MonkeyPatch) -> None:
    """Event writers are module globals that outlive a training."""
    monkeypatch.setattr(writer, "EVENT_WRITERS", [])
    monkeypatch.setattr(writer, "EVENT_STORAGE", [])
    torch.multiprocessing.set_start_method("spawn", force=True)  # nerfacto's own data manager insists on it


def _attempt(dataset: Path) -> Path:
    attempt = dataset / ".mini-mesh" / "runs" / "r" / "attempts" / "1"
    (attempt / "producers").mkdir(parents=True)
    return attempt


def _records(attempt: Path) -> list[dict[str, Any]]:
    (path,) = (attempt / "producers").iterdir()
    return [json.loads(line) for line in path.read_text().splitlines()]


def _config(dataset: Path) -> TrainerConfig:
    config = copy.deepcopy(method_configs["nerfacto"])
    config.output_dir, config.experiment_name, config.timestamp = dataset / "train", "lego", "run"
    config.vis = "tensorboard"
    config.viewer.quit_on_train_completion = True
    config.machine.device_type = "cpu"
    config.mixed_precision = False
    config.logging.steps_per_log = 1
    config.logging.profiler = "none"
    config.logging.local_writer.enable = False
    config.max_num_iterations = STEPS
    config.steps_per_save = config.steps_per_eval_image = STEPS // 2
    config.steps_per_eval_batch = config.steps_per_eval_all_images = 10**9
    config.pipeline.datamanager = VanillaDataManagerConfig(
        dataparser=BlenderDataParserConfig(data=Path("tests/data/lego_test")),
        train_num_images_to_sample_from=1,
        train_num_rays_per_batch=4,
    )
    model = config.pipeline.model
    model.implementation = "torch"
    model.eval_num_rays_per_chunk = 512
    model.num_proposal_samples_per_ray, model.num_nerf_samples_per_ray = (16, 8), 8
    model.log2_hashmap_size = 10
    return config


def _train(config: TrainerConfig) -> tuple[dict[str, torch.Tensor], list[int]]:
    """The weights and the digests of the random states after training CONFIG from a fixed seed."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    writer.EVENT_WRITERS.clear()
    config.save_config()
    trainer = Trainer(config)
    trainer.setup()
    trainer.train()
    states = (torch.get_rng_state().tolist(), random.getstate(), np.random.get_state())
    return trainer.pipeline.state_dict(), [zlib.crc32(repr(state).encode()) for state in states]


def test_reporting_changes_nothing_in_the_training(tmp_path: Path) -> None:
    _train(_config(tmp_path / "first"))  # imports modules, some of which draw random numbers once
    plain, watched = tmp_path / "plain", tmp_path / "watched"
    expected, expected_states = _train(_config(plain))
    config = _config(watched)
    attempt = config.live.attempt_dir = _attempt(watched)
    weights, states = _train(config)

    assert states == expected_states
    assert weights.keys() == expected.keys()
    assert all(torch.equal(weights[name], expected[name]) for name in expected)
    run = "train/lego/nerfacto/run"
    assert ".mini-mesh" not in (watched / run / "config.yml").read_text()

    records = _records(attempt)
    assert [r["pseq"] for r in records] == list(range(1, len(records) + 1))
    assert (records[0]["type"], records[0]["data"]["run"]) == ("train.config", run)
    data: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        data.setdefault(record["type"], []).append(record["data"])
    assert data["progress"][-1]["done"] == data["progress"][-1]["total"] == STEPS
    last = [r["values"] for r in data["scalars"] if r["step"] == STEPS - 1]
    assert "Train Loss" in last[-1] and "Train Loss Dict/rgb_loss" in last[-1]
    # only the latest checkpoint is kept, and a deleted one is reported as gone
    assert data["checkpoint"][0] == {"step": STEPS // 2, "present": True}
    assert {"step": STEPS // 2, "present": False} in data["checkpoint"]
    assert data["checkpoint"][-1] == {"step": STEPS - 1, "present": True}
    (offer,) = data["artifact"]
    assert (offer["role"], offer["meta"]["step"]) == ("eval_image", STEPS // 2)
    image = next(watched / name for name in offer["files"] if name.endswith("/img.jpg"))
    assert Image.open(image).size == (100, 50)  # the photo beside the rendering


def test_values_that_are_not_finite_are_reported_as_missing(tmp_path: Path) -> None:
    attempt = _attempt(tmp_path)
    hook = LiveHook(LiveConfig(), attempt)
    hook.write_scalar("loss", torch.tensor(float("nan")), step=3)
    hook.write_scalar("psnr", 20.0, step=5)
    hook.close(step=5)
    scalars = [r["data"] for r in _records(attempt) if r["type"] == "scalars"]
    assert scalars == [{"step": 3, "values": {"loss": None}}, {"step": 5, "values": {"psnr": 20.0}}]


def test_reports_count_as_live_work_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A preview that uses all it may gets less when the reports take time."""
    now, live = [0.0], [0.0]

    def work(seconds: float) -> None:
        now[0] += seconds
        live[0] += seconds

    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    hook = LiveHook(LiveConfig(train_share=0.9), _attempt(tmp_path))
    monkeypatch.setattr(hook.producer, "put", lambda *_: work(0.02))
    look = SimpleNamespace(after_step=lambda _: work(0.2) if hook.budget.left > 0 else None)
    monkeypatch.setattr(hook, "preview", look)
    for step in range(500):
        now[0] += 1.0
        hook.write_scalar("loss", 1.0, step)
        hook.after_step(step)
        hook.after_checkpoint(tmp_path)
    assert 45 < live[0] <= 50.3, "a tenth of the training time, at most a burst more"


def test_a_training_outlives_its_reports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The attempt's directory is gone, as after a full or an unmounted disk."""
    config = _config(tmp_path)
    config.live.attempt_dir = tmp_path / ".mini-mesh" / "runs" / "r" / "attempts" / "1"
    _train(config)
    assert (tmp_path / "train/lego/nerfacto/run/nerfstudio_models" / f"step-{STEPS - 1:09d}.ckpt").is_file()
    assert capsys.readouterr().out.count("no more news") == 1
