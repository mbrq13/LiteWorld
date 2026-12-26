import csv
import json

import numpy as np
import pytest
import torch

from liteworld.cf.data import RAD
from liteworld.skills.learn import Policy, chosen
from liteworld.skills.physical import Lab, regain
from liteworld.skills.pool import BANK, DATA, Tracker, branch, scenario
from liteworld.skills.pulse import pulse
from liteworld.skills.run import Switch, jobs


def test_gate_disjoint_and_cost():
    assert not set(jobs("baseline")) & set(jobs("skills"))
    assert len(jobs("skills")) == 960
    r = list(csv.DictReader(open("results/skills/pilot.csv")))
    assert len(r) == 64
    assert all(772 < int(x["ticks"]) <= 822 and int(x["seed"]) < 1040000 for x in r)
    assert scenario(1050000, "mixed").impact == 41


def test_support_requires_motion_and_clean_contact():
    w = [dict(unstable=0, body=0, barrier=0, limb=0, support=0.7, x=i * 0.03) for i in range(5)]
    assert regain(w, 0) == 5
    for issue in ("unstable", "body", "limb", "barrier"):
        assert regain([dict(r, **{issue: 1}) for r in w], 0) is None
    assert regain([dict(r, x=0.0) for r in w], 0) is None
    assert regain([dict(r, support=0.02) for r in w], 0) is None


def test_trajectory_clock_refractory_period():
    ctl = Switch("analytic", 0)
    h = np.zeros((10, 48))
    ref = np.array([0.9, 0.0, 0.0])
    a = [ctl.choose(h, ref, ref, None)[2] for _ in range(15)]
    assert np.flatnonzero(a).tolist() == [0, 7, 14]


def test_cmd_bounds_and_release():
    ref = np.array([1.0, 0.0, 0.0])
    for action in BANK:
        for s in (np.zeros(9), np.full(9, 20.0)):
            u = pulse(action, 0, s, ref, ref)
            assert (abs(u - ref) <= RAD + 1e-6).all()
            np.testing.assert_array_equal(pulse(action, 11, s, ref, ref), ref)


def test_replay_option_and_equal_selection_cost():
    path = DATA / "1020000.npz"
    if not path.exists():
        pytest.skip("generate the pilot first")
    with np.load(path) as d:
        sim = Lab()
        sim.begin(scenario(1020000))
        for arm in ["uniform", "failure", "viable"]:
            assert len(set(chosen(d, arm, 1020000))) == 3
        i = 3
        p = tuple(d[key][i] for key in ("integration", "memory", "last"))
        info = json.loads(str(d["meta"]))[i]
        tr = Tracker()
        tr.obstacle = np.array(info["obs"]) if info["obs"] is not None else None
        tr.age = info["age"]
        for j in (1, 6, 1):
            y = branch(
                sim,
                info["t"],
                p,
                np.array(info["state"], dtype="f"),
                tr,
                np.array(info["base"]),
                BANK[j],
            )
            np.testing.assert_allclose(y, d["y"][i, j], atol=2e-6)


def test_policy_inputs():
    x = torch.zeros(2, 153)
    m = Policy().eval()
    assert m(x).shape == (2, 8, 4)
    assert torch.isfinite(m(x)).all()


def test_goal_copy(monkeypatch):
    from types import SimpleNamespace as NS

    from liteworld.skills.external import install

    class Stub:
        def __init__(self, *a):
            pass

        def choose(self, h, ref, base, obs):
            return (base + np.array([-0.2, 0.0, 0.0]),)

    monkeypatch.setattr("liteworld.skills.external.Switch", Stub)
    r = NS(last_action=np.zeros(12))
    goal = NS(speed=1.0)
    r.build_observation = lambda sim, g: np.r_[np.zeros(6), g.speed * 2, np.zeros(38)]
    sim = NS(
        proprio=NS(
            base=NS(lin_vel=np.zeros(3)),
            imu=NS(ang_vel=np.zeros(3)),
            joint=NS(pos=np.zeros(12), vel=np.zeros(12)),
        )
    )
    p = NS(robot=r, first_reset=False)
    install(p, [])
    assert r.build_observation(sim, goal)[6] == pytest.approx(1.6)
    assert goal.speed == 1.0


def test_supplementary_push_is_the_only_difference():
    from liteworld.skills.impulse import FORCES, task
    from liteworld.skills.impulse import jobs as impulse_jobs

    assert len(set(impulse_jobs())) == 360
    for force in FORCES:
        changed = task(1070000, force).record()
        assert changed["impact"] == 30
        changed["push"] = 0
        assert changed == task(1070000, 0).record()


def test_all_starts_with_one_physics_budget():
    for n in (32, 160):
        records = list(csv.DictReader(open("results/skills/curricula.csv")))
        arms = [r for r in records if int(r["n"]) == n]
        assert len(arms) == 3
        assert len({(a["updates"], a["steps"]) for a in arms}) == 1
        assert all(int(a["selected"]) == 3 * n for a in arms)
