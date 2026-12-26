import numpy as np
import pytest
import torch

from liteworld.v2.control import metric
from liteworld.v2.course import FAR, CourseSim, course, rays
from liteworld.v2.data import DATA, OUT, manifest, resolution
from liteworld.v2.diagnostics import rates
from liteworld.v2.model import Cache, Predictor
from liteworld.v2.planner import Planner, points, tail_cost
from liteworld.v2.train import load

torch.set_num_threads(1)


def test_camera_rays_depth_and_hidden_shift():
    sim = CourseSim()
    c = course(210012, "barrier")
    s = sim.begin(c)
    d = sim.depth(80)
    assert d.dtype == np.uint8 and d.shape == (80, 80)
    assert points(d, s) is not None
    cam = sim.d.cam("ego")
    # Analytic forward depth to plane along a bottom pixel at the reset pose.
    v, norm = rays(80)
    i = 75 * 80 + 40
    vec = cam.xmat.reshape(3, 3) @ v[i]
    expected = -cam.xpos[2] / vec[2] / norm[i]
    assert d[75, 40] * FAR / 255 == pytest.approx(expected, abs=0.009)
    sim.set_physics(c.physics)
    np.testing.assert_array_equal(d, sim.depth(80))
    sim.begin(c)
    strikes = []
    for t in range(28):
        *_, events = sim.advance(t, np.array([1.0, 0.0, 0.0]))
        strikes.append(events[2])
    assert any(strikes)
    sim.begin(c)
    np.testing.assert_array_equal(d, sim.depth(80))


def test_ramp_pose_and_vertical_filter():
    sim = CourseSim()
    c = course(510000, "ramp")
    sim.begin(c)
    for t in range(42):
        s, *_ = sim.advance(t, np.array([0.95, 0.0, 0.0]))
    assert sim.d.qpos[2] > 0.54 and 0.25 < s[7] < 0.4


@pytest.mark.parametrize("arch", ["gru", "attention", "rssm"])
def test_no_future_observation_or_command(arch):
    net = Predictor(arch).eval()
    h = torch.randn(4, 10, 48)
    d = torch.rand(4, 3, 40, 40)
    u = torch.randn(4, 8, 3)
    z, _ = net.encode(h, d)
    out = net.rollout(h[:, -1, :9], z, u)
    assert [x.shape for x in out] == [(4, 8, 9), (4, 8, 3), (4, 8, 35)]
    u[:, 4:] += 10
    for x, y in zip(out, net.rollout(h[:, -1, :9], z, u)):
        torch.testing.assert_close(x[:, :4], y[:, :4])
    p = net.risk(out[1])
    assert (p[:, 1:] >= p[:, :-1]).all()
    assert torch.all((p >= 0) & (p <= 1))


def test_episode_boundaries_and_masking():
    if not DATA.exists():
        pytest.skip("Requires V2 pilot generation")
    data = Cache("pilot", "val", "cpu")
    a, b = data.ranges[1]
    k = (data.ids[:, 0] == a).nonzero()[0]
    h, d, u, y, g, e, mask = data.batch(k, 10)
    assert torch.equal(h[:, 0], h[:, -1]) and torch.equal(d[:, 0], d[:, -1])
    with np.load(data.files[1]) as rec:
        torch.testing.assert_close(y[0, 0], torch.tensor(rec["h"][1, :9]))
    k = (data.ids[:, 0] == data.ids[:, 2] - 1).nonzero()[0]
    *_, e, mask = data.batch(k, 10)
    assert mask.sum() == 1 and e[0, 0, 1] == 1
    a, b = manifest("pilot").values()
    assert not set(a) & set(b)


def test_cvar_and_risk_discrimination():
    torch.testing.assert_close(
        tail_cost(torch.tensor([0.0, 0.1, 0.2, 0.4])), torch.tensor([0.0, 0.5, 1.0, 1.0])
    )
    x = rates(np.array([0.2, 0.4, 0.8, 0.9]), np.array([0.0, 0.0, 1.0, 1.0]), 0.5)
    assert x["ap"] == 1 and x["auc"] == 1 and x["precision"] == 1 and x["recall"] == 1
    assert x["brier"] == pytest.approx(0.0625)


def test_truncation_and_goal_penalties():
    row = dict(
        state=np.zeros((5, 9)),
        poses=np.zeros((6, 3)),
        events=np.zeros((5, 3), bool),
        task={"speed": 1, "impact": 34, "change": 16},
        u=np.zeros((5, 3)),
        seed=1,
        kind="id",
        method="B0",
    )
    row["state"][:, 0] = 1
    row["events"][-1, 1] = True
    row["poses"][-1, 0] = 4.5
    r = metric(row)
    assert not r["success"] and r["effective_m"] == 0 and r["time_capped"] == 6
    assert r["vx"] == pytest.approx(np.sqrt(55 / 60)) and r["adapt_s"] == pytest.approx(1.8)


def test_learned_plan_bounds_and_reset():
    if not (OUT / "calibration.json").exists():
        pytest.skip("Requires trained V2")
    model = load("V")
    c = model.spec["length"]
    s = CourseSim()
    state = s.begin(course(510009, "barrier"))
    h = np.zeros((c, 48), np.float32)
    h[:, :9] = state
    d = np.stack([s.depth(resolution())] * c)
    planners = [Planner(model, [[1.0] * 3, [0.0] * 3], "V2-R", 22) for _ in range(2)]
    ref = np.array([1.0, 0, 0])
    a, b = [p.plan(h, d, ref, np.zeros(3), points(d[-1], state)) for p in planners]
    for i, j in zip(a, b):
        np.testing.assert_array_equal(i, j)
    assert (np.abs(a[0] - ref) <= [0.361, 0.651, 0.541]).all()
    assert np.isfinite(a[2]).all() and a[2].shape == (8, 2)


def test_first_alarm_and_timeout():
    from liteworld.v2.diagnostics import warnings_before_event

    row = {"events": np.zeros((12, 3)), "risk": np.zeros((12, 3))}
    row["events"][5:7, 2] = 1
    row["risk"][[0, 3, 7], 2] = 0.8
    p, y, lead = warnings_before_event(row, 2, 0.7, 4)
    assert lead == 0.3
    assert len(p) == 6 and y.tolist() == [False] * 2 + [True] * 4
    assert len(warnings_before_event(row, 1, 0.2, 4)[0]) == 9
    row["events"][-1, 1] = 1
    p, y, lead = warnings_before_event(row, 1, 0.2, 4)
    assert len(p) == 12 and y.sum() == 4 and lead == 0
