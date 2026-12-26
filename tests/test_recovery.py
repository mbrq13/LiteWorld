import json

import numpy as np
import pytest
import torch

from liteworld.cf.data import RAD, CourseSim
from liteworld.cf.inside import Rescore
from liteworld.cf.model import Model, objective
from liteworld.cf.trials import factory
from liteworld.recovery.acquire import ARMS, ROOT, branch, scenario, select
from liteworld.recovery.control import Overlay
from liteworld.recovery.oracle import OUT


def test_fresh_gate_and_sources():
    g = json.loads((OUT / "gate.json").read_text())
    assert len(g["rows"]) == g["n"] == 46
    assert all(910000 <= r["seed"] < 910048 for r in g["rows"])
    assert sum(max(r[k]["saved"] for k in ("bank", "pulse", "cem")) for r in g["rows"]) == 31
    assert (scenario(950000).change, scenario(950000).impact) == (13, 38)
    assert (scenario(920000).change, scenario(920000).impact) == (16, 34)


def test_state_and_action_selection():
    w = np.arange(1, 16, dtype=float)
    rng = np.random.default_rng(72)
    scores = rng.random((15, 3, 49))
    events = rng.random((15, 3)) > 0.84
    for a in ARMS:
        t, i = select(920001, a, events, w, scores)
        t2, i2 = select(920001, a, events, w, scores)
        np.testing.assert_array_equal(t, t2)
        np.testing.assert_array_equal(i, i2)
        assert len(set(t)) == 5 and np.all(i[:, 0] == 0)
        assert all(len(set(row)) == 4 for row in i)
        if a == "active":
            for j, y in zip(t, i):
                assert y[1] == scores[j, 0, 1:].argmax() + 1


def test_real_sequential_branch_replay():
    path = ROOT / "920000.npz"
    if not path.exists():
        pytest.skip("run recovery acquire first")
    with np.load(path) as d:
        sim = CourseSim()
        c = scenario(920000)
        sim.begin(c)
        ref = np.r_[c.speed, 0.0, 0.0]
        assert (abs(d["proposals"] - ref) <= RAD + 1e-6).all()
        for arm in ARMS:
            t = d[arm + "_t"][0]
            state = [d[name][t] for name in ("integration", "memory", "last")]
            u = d["proposals"][t, d[arm + "_i"][0, 1]]
            y = branch(sim, t, state, u)
            np.testing.assert_array_equal(y, d[arm + "_y"][0, 1])
            assert abs(sim.d.time - state[0][0] - 0.6) < 1e-7


def test_risk_overlay_matches_unadapted_m1():
    torch.set_num_threads(1)
    x = torch.zeros(10, 48).numpy()
    x[:, 7] = 0.32
    img = np.full((10, 80, 80), 255, dtype=np.uint8)
    out = []
    for cls, arm in ((Rescore, "direct"), (Overlay, "prior")):
        ctl = cls(factory("Guard", 551, 0.45, 0.25), arm, 131, 1.0)
        out.append(ctl.plan(x, img, np.array([0.9, 0.0, 0.0]), np.zeros(3), None))
    for a, b in zip(*out):
        np.testing.assert_allclose(a, b, atol=1e-6)


def test_masked_physics_tail():
    net = Model("direct")
    x = torch.randn(1, 780)
    u = torch.randn(1, 4, 6, 3)
    y = torch.zeros(1, 4, 6, 15)
    y[..., 14] = 1.0
    y[0, 0, 1, 10] = 1.0
    y[0, 0, 2:, 14] = 0.0
    loss = objective(net, x, u, y, 0.025)[0]
    y[0, 0, 2:, :9] = 80.0
    torch.testing.assert_close(loss, objective(net, x, u, y, 0.025)[0])


def test_support_residual_bounds_and_zero_authority():
    from liteworld.recovery.residual import bias

    for h in [0.05, 0.16, 0.21, 0.26, 0.34]:
        np.testing.assert_array_equal(bias(h, 0.0), np.zeros(12))
        v = bias(h, 0.15).reshape(4, 3)
        assert abs(v).max() <= 0.15 and not v[:, 0].any()
        np.testing.assert_allclose(2 * v[:, 1], -v[:, 2])
        if h >= 0.26:
            assert not v.any()
