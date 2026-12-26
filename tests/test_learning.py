import json
from pathlib import Path

import numpy as np
import pytest
import torch

from liteworld.controllers.base import LIMIT
from liteworld.data.episodes import audit, history_row
from liteworld.data.windows import windows
from liteworld.evaluation.metrics import metrics
from liteworld.evaluation.report import interval
from liteworld.evaluation.scenarios import scenario
from liteworld.models.world import World, restore
from liteworld.planning.cem import CEM

torch.set_num_threads(1)
CFG = json.loads(Path("configs/experiment.json").read_text())


def test_causal_window_privileged_isolation():
    with np.load("datasets/train/10000.npz") as d:
        data = dict(d)
    s, h, u, y = windows(data, 10, 6)
    np.testing.assert_equal(
        h[0, -1].astype("f"),
        history_row(
            data["s"][10], data["q"][10], data["v"][10], data["action"][9, -1], data["u"][9]
        ),
    )
    np.testing.assert_equal(y[0], data["s"][11:17])
    np.testing.assert_equal(u[0], data["u"][10:16])
    for key in ("physical", "force", "ref", "torque"):
        data[key][:] = 99
    for x, z in zip((s, h, u, y), windows(data, 10, 6)):
        np.testing.assert_equal(x, z)
    data["s"][11:] = 100
    data["u"][10:] = 100
    np.testing.assert_equal(windows(data, 10, 6)[1][0], h[0])


def test_split_and_episode_integrity():
    manifest = json.loads(Path("results/pilot_manifest.json").read_text())
    assert audit(manifest)["train"]["steps"] >= 5000
    manifest["val"].append(manifest["train"][0])
    with pytest.raises(AssertionError):
        audit(manifest)


@pytest.mark.parametrize("context", [True, False])
def test_rollout_restore_and_causality(tmp_path, context):
    torch.manual_seed(24)
    model = World(context)
    s, h, u = torch.randn(3, 9), torch.randn(3, 10, 48), torch.randn(3, 6, 3)
    model.normalize_from_train(s, h, u, None)
    y = model(s, h, u)
    assert y.shape == (3, 6, 9)
    z = model.encode(h)
    for i in range(6):
        s1 = s if i == 0 else y[:, i - 1]
        torch.testing.assert_close(y[:, i], model.rollout(s1, u[:, i : i + 1], z)[:, 0])
    path = tmp_path / "test.pt"
    torch.save(dict(context=context, cfg=CFG, state=model.state_dict()), path)
    torch.testing.assert_close(restore(path)(s, h, u), y)
    u[:, 3:] += 50
    torch.testing.assert_close(model(s, h, u)[:, :3], y[:, :3])


def test_cem_bounds_reproducibility():
    models = [World() for _ in range(3)]
    planners = [CEM(models, CFG, 44) for _ in range(2)]
    for sign in [1, -1, 1]:
        a, b = [p.plan(np.zeros(9), np.zeros((10, 48)), sign * LIMIT) for p in planners]
        np.testing.assert_equal(a, b)
        assert np.all(np.abs(a) <= LIMIT)
        assert np.all(np.abs(a - sign * LIMIT) <= [0.361, 0.281, 0.461])


def test_metrics_recovery_and_failure():
    ref = np.tile([1.0, 0.0, 0.0], (80, 1))
    s = ref.copy()
    s[36:40] = 0
    m = metrics(ref, s, np.zeros((81, 3)), False, True)
    assert m["recovery_s"] == 0.4 and m["vx"] == pytest.approx(np.sqrt(0.05))
    m = metrics(ref, ref[:30], np.zeros((31, 3)), True, True)
    assert m["fall"] == 1 and m["forward_m"] == 3 and m["recovered"] == 0
    assert m["score"] == pytest.approx(np.sqrt(50 / 80))
    assert interval([1, 1, 1])["lo"] == 1
    assert interval([])["mean"] is None


def test_references_paired():
    u = scenario("nominal", 90000)[0]
    for name in ("id", "shift", "load", "slip"):
        np.testing.assert_equal(u, scenario(name, 90000)[0])


def test_selected_checkpoint_matches_training_statistics():
    from liteworld.data.windows import tensors
    from liteworld.models.train import objective

    path = Path("runs/pilot/ctx0.pt")
    if not path.exists():
        pytest.skip("Run pilot training or use the supplied checkpoints")
    model = restore(path)
    s, h, u, _ = tensors("pilot", "train", CFG, "cpu")
    torch.testing.assert_close(s.mean(0), model.sm)
    torch.testing.assert_close(h.mean((0, 1)), model.hm)
    torch.testing.assert_close(u.mean((0, 1)), model.um)
    s, h, u, y = tensors("pilot", "val", CFG, "cpu")
    expected = json.loads(Path("results/pilot_ctx0.json").read_text())["best_loss"]
    with torch.no_grad():
        actual = objective(model(s, h, u), y, model.sd)
    assert actual.item() == pytest.approx(expected, rel=1e-5)
