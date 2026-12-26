import json

import numpy as np
import pytest
import torch

from liteworld.cf.control import constrain
from liteworld.cf.data import RAD, ROOT, CourseSim, H, commands, rollout
from liteworld.cf.evidence import pair_score
from liteworld.cf.model import Model, cumulative, inputs, objective
from liteworld.cf.trials import jobs, task
from liteworld.v2.course import Course


def test_disk_branch_reconstruction():
    path = ROOT / "train/710000.npz"
    if not path.exists():
        pytest.skip("Generate pilot data first")
    sim = CourseSim()
    with np.load(path) as d:
        sim.begin(Course(**json.loads(str(d["task"]))))
        for i in (3, 5, 0):
            snap = [d[k][i] for k in ["integration", "memory", "last"]]
            for j in (2, 0, 2):
                np.testing.assert_array_equal(
                    rollout(sim, d["t"][i], snap, d["u"][i, j], None), d["y"][i, j]
                )


@pytest.mark.parametrize("arch", ["direct", "latent", "blind"])
def test_prefix_and_observability(arch):
    m = Model(arch)
    x = torch.randn(2, 780)
    u = torch.randn(2, H, 3)
    logits, s = m(x, u)
    if arch == "blind":
        x[:, 480:] = 1e3
    u[:, 3:] += 5
    a, b = m(x, u)
    torch.testing.assert_close(a[:, :3], logits[:, :3])
    torch.testing.assert_close(b[:, :3], s[:, :3])
    assert (cumulative(logits).diff(dim=1) >= 0).all()


def test_censored_loss():
    m = Model("direct")
    x = torch.zeros(2, 780)
    u = torch.zeros(2, 6, H, 3)
    y = torch.zeros(2, 6, H, 15)
    y[:, :, :3, -1] = 1
    y[:, :, 2, 10] = 1
    before = objective(m, x, u, y, 0.025)[0]
    y[:, :, 3:, :9] = 10
    u[:, :, 3:] = 50
    torch.testing.assert_close(before, objective(m, x, u, y, 0.025)[0])


def test_history_image_causality_and_rank():
    h = np.zeros((12, 48))
    d = np.zeros((12, 80, 80))
    a = inputs(h, d, np.array([4]))
    h[5:] = 3
    d[5:] = 12
    np.testing.assert_array_equal(inputs(h, d, np.array([4])), a)
    hit = np.array([[1, 0, 0], [0, 0, 0]])
    assert pair_score(hit, hit) == 1 and pair_score(-hit, hit) == 0
    assert pair_score(0 * hit, hit) == 0.5


def test_matched_contract():
    for k in ("mass", "weak", "slip", "mixed"):
        r = np.array([task(k, 802000).speed, 0, 0])
        assert (np.abs(commands(r) - r) <= RAD + 1e-6).all()
        assert (np.abs(constrain(r, np.ones(3) * 100) - r) <= RAD + 1e-6).all()
    parts = [
        set((job[1], job[2]) for job in jobs(stage))
        for stage in ["validation", "learned", "baselines", "transfer"]
    ]
    assert parts[1] == parts[2] and len(parts[1]) == 120
    assert not (parts[0] & parts[1] or parts[1] & parts[3])


def test_guarded_fallback_and_risk_bounds(monkeypatch):
    from liteworld.cf import control

    def all_unsafe(method, seed, x, u):
        n = len(x)
        risk = torch.full((n, 3), 0.9)
        risk[2, 1] = 0.3
        return risk, torch.zeros(n, H, 11), torch.zeros(n, 3)

    monkeypatch.setattr(control, "forecast", all_unsafe)
    ref = np.array([0.95, 0.0, 0.0])
    base = np.array([0.82, 0.4, -0.1])
    cmd, p, fallback, _, idx = control.decide(
        "direct", 131, "chance", np.zeros(780), ref, base, base, True
    )
    assert fallback and idx == 2
    assert (np.abs(cmd - ref) <= RAD + 1e-6).all() and (cmd[1:] == base[1:]).all()
    assert p[1] > 0.18


def test_external_goal_is_immutable(monkeypatch):
    from types import SimpleNamespace as Obj

    from liteworld.cf import external

    ref = Obj(vx=1.0, vy=0.0, yaw=0.2)
    robot = Obj(
        build_observation=lambda s, g: np.r_[
            np.zeros(6), 2 * g.vx, 2 * g.vy, 0.25 * g.yaw, np.zeros(36)
        ],
        last_action=np.zeros(12),
    )
    pipeline = Obj(robot=robot, first_reset=False)
    sim = Obj(
        proprio=Obj(
            joint=Obj(pos=np.zeros(12), vel=np.zeros(12)),
            base=Obj(lin_vel=np.zeros(3)),
            imu=Obj(ang_vel=np.zeros(3)),
        )
    )
    log = []
    monkeypatch.setattr(external, "decide", lambda *a, **kw: (np.array([0.72, 0, 0.2]),))
    external.install(pipeline, log)
    for _ in range(5):
        obs = robot.build_observation(sim, ref)
        np.testing.assert_allclose(obs[6:9], [1.44, 0, 0.05])
        assert (ref.vx, ref.vy, ref.yaw) == (1.0, 0.0, 0.2)
    assert sum(log) == 5
    pipeline.first_reset = True
    assert robot.build_observation(sim, ref)[6] == 2


def test_restored_prefix_before_physics_switch():
    from liteworld.cf.data import restore, snap

    sim = CourseSim()
    c = task("weak", 800123)
    sim.begin(c)
    u = np.array([0.9, 0.1, -0.1])
    for tick in range(c.change - 1):
        sim.advance(tick, u)
    saved = snap(sim)

    def play():
        out = []
        for t in range(c.change - 1, c.change + 3):
            out.extend(sim.advance(t, u))
        return out

    first = play()
    restore(sim, c.change - 1, saved)
    for x, y in zip(first, play()):
        np.testing.assert_array_equal(x, y)
