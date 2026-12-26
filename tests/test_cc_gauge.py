"""Validate the official Stress grid, checkpoints and frozen controller inputs."""

import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from liteworld.cc import gauge

UPSTREAM = Path(".cache/cf/RoboGauge")
DEPS = Path(".cache/cf/deps")
FIXTURES = Path("results/cc/gauge/fixtures.json")


def synthetic(terrain="flat", friction=0.6, level=None):
    fields = {q: "0.5000 ± 0.0000" for q in ("mean", "mean@25", "mean@50")}
    row = {
        "terrain_name": terrain,
        "terrain_level": level or 0,
        "success": {f"Seed_{i}_BaseMass_0_Friction_{friction}": True for i in range(3)},
        "summary": {"terrain_quality_score": fields},
        "terrain_weighted_summary": {name: fields for name in gauge.METRICS},
    }
    return {
        "model_path": "{ROBOGAUGE_ROOT_DIR}/resources/models/go2/go2_cts_max2_100k.pt",
        f"{terrain}_{level}_baseMass0_friction{friction}": None if level == 0 else row,
    }


def test_documented_stress_grid():
    assert len(set(gauge.FULL)) == 63
    argv = gauge.arguments("moe137", "demo")
    assert argv[1] == "go2_moe"
    assert argv[6:13] == "flat slope_fd slope_bd stairs_fd stairs_bd wave obstacle".split()
    assert argv[13:25] == "--num-processes 1 --seeds 0 1 2 --search-seeds 0 1 2 3 4".split()
    assert argv[25:] == "--frictions 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 --headless".split()


def test_archives_preserve_native_profiles():
    root = FIXTURES.parent
    record = json.loads((root / "profile.json").read_text())
    assert record["full_benchmark_score"] is None
    for policy, data in record["policies"].items():
        directory = root / "profiles" / policy
        archive = directory / "logs.tar.gz"
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == data["log_archive_sha256"]
        with tarfile.open(archive) as logs:
            names = logs.getnames()
            assert sum(name.endswith("/results.yaml") for name in names) == 26
            (native,) = [n for n in names if n.endswith("/stress_benchmark_results.yaml")]
            result = logs.extractfile(native).read()
            assert result == (directory / "profile_only.yaml").read_bytes()
            assert hashlib.sha256(result).hexdigest() == data["profile_only_yaml_sha256"]


def test_no_partial_or_mixed_benchmark():
    flat = synthetic()
    failed = synthetic("wave", level=0)
    assert gauge.read_cells(failed, "cts100")[("wave", 0.6)]["success"] is False
    with pytest.raises(ValueError, match="63"):
        gauge.aggregate("cts100", "partial", [flat, failed])
    with pytest.raises(ValueError, match="Duplicate"):
        gauge.aggregate("cts100", "duplicate", [flat, flat])
    with pytest.raises(ValueError, match="wrong"):
        gauge.read_cells(flat, "moe137")
    with pytest.raises(ValueError, match="Invalid level"):
        gauge.read_cells(synthetic("flat", level=0), "cts100")
    flat["flat_None_baseMass0_friction0.6"]["success"].popitem()
    with pytest.raises(ValueError, match="Incomplete"):
        gauge.read_cells(flat, "cts100")


@pytest.mark.skipif(not DEPS.exists(), reason="requires configs/gauge.lock")
def test_resume_and_level_zero(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(DEPS))
    monkeypatch.setitem(sys.modules, "mujoco", SimpleNamespace(__version__="3.2.3"))
    launched = []
    received = []

    def pipeline(argv):
        def run():
            terrain = argv[argv.index("--stress-terrain-names") + 1]
            friction = float(argv[argv.index("--frictions") + 1])
            launched.append((terrain, friction))
            return synthetic(terrain, friction, None if terrain == "flat" else 0)

        def aggregate_results(rows):
            received.extend(rows)
            return {
                k: v
                for t, f in launched
                for k, v in synthetic(t, f, None if t == "flat" else 0).items()
            } | {"scores": {}}

        return SimpleNamespace(
            run=run, add_static_info=lambda *args: None, aggregate_results=aggregate_results
        )

    monkeypatch.setattr(gauge, "pipeline_for", pipeline)
    gauge.run(tmp_path, "cts100", "test", limit=2)
    assert len(launched) == 2 and not received
    assert not (tmp_path / "stress_benchmark_results.yaml").exists()
    with pytest.raises(ValueError, match="Resume"):
        gauge.run(tmp_path, "moe137", "test")
    gauge.run(tmp_path, "cts100", "test")
    assert launched == list(gauge.FULL)
    assert len(received) == 63 and sum(r["level"] == 0 for r in received) == 54
    assert (tmp_path / "stress_benchmark_results.yaml").exists()


@pytest.mark.parametrize("policy", gauge.MODELS)
def test_sensor_contract_and_frozen_inference(policy):
    frames = json.loads(FIXTURES.read_text())[policy]
    default = np.array([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1, -1.5, -0.1, 1, -1.5], "f")
    previous = np.zeros(12)
    for frame in frames:
        w, x, y, z = frame["quat_wxyz"]
        gravity = [2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x * x + y * y) - 1]
        cmd = np.clip(frame["command"], [-1, -1, -2], [1, 1, 2])
        expected = np.concatenate(
            [
                np.array(frame["gyro"]) / 4,
                gravity,
                cmd * [2, 2, 0.25],
                frame["q"] - default,
                np.array(frame["dq"]) / 20,
                previous,
            ]
        )
        np.testing.assert_allclose(frame["observation"], expected, atol=1e-7, rtol=0)
        previous = np.array(frame["action"], "f")
        np.testing.assert_array_equal(frame["target"], default + 0.25 * previous)
    if not UPSTREAM.exists():
        pytest.skip("sensor contract checked, requires RoboGauge for JIT replay")
    model = torch.jit.load(
        UPSTREAM / "resources/models/go2" / gauge.MODELS[policy][1], map_location="cpu"
    )
    model.eval()
    with torch.no_grad():
        model.reset()
        history = torch.zeros(1, 5, 45)
        for frame in frames:
            obs = torch.tensor([frame["observation"]], dtype=torch.float32)
            result = model(obs)
            action = result[0] if policy == "moe137" else result
            np.testing.assert_allclose(action[0].numpy(), frame["action"], atol=2e-6, rtol=0)
            history = torch.cat([history[:, 1:], obs[:, None]], dim=1)
            assert torch.equal(model.history, history)
        model.reset()
        assert not model.history.count_nonzero()


@pytest.mark.skipif(not (DEPS.exists() and UPSTREAM.exists()), reason="fetch RoboGauge first")
def test_reaggregate_native_profiles():
    subprocess.run(
        [sys.executable, "scripts/cc_gauge.py", "verify"],
        env={**os.environ, "PYTHONPATH": str(Path("src").resolve())},
        check=True,
    )
