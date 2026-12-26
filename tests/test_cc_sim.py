"""CPU, one diagnostic scenario key, no calibration or study splits."""

import math
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest
import torch

from liteworld.cc.sim import ACTIONS, GROUPS, KINDS, LEVELS, Sim

ROOT = Path(".cache/cf/RoboGauge/resources")
EXPORT = {"cts": "go2_cts_max2_100k.pt", "moe": "go2_moe_cts_137k_0.6739.pt"}
HOME = np.array([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1, -1.5, -0.1, 1, -1.5], "f")
SEED = 7


@pytest.fixture(scope="module")
def sims():
    if not ROOT.is_dir():
        pytest.skip("fetch pinned assets with scripts/fetch_gauge.sh")
    return {c: Sim(c) for c in EXPORT}


def test_public_banks():
    assert len(KINDS) == 6 and tuple(LEVELS) == KINDS
    for levels in LEVELS.values():
        assert len(levels) == 5 and 0 < levels[0] and all(np.diff(levels) > 0)
    assert len(set(ACTIONS)) == len(ACTIONS) == len(GROUPS)
    assert ACTIONS[0] == GROUPS[0] == "noop"
    assert set(GROUPS[1:]) == {"command", "joint", "feedback", "switch"}


def test_matching_and_observation_isolation(sims):
    a, b = sims.values()
    a.reset("force", 65, SEED)
    b.reset("force", 65, SEED)
    assert 75 <= a.metrics()["onset"] == b.metrics()["onset"] < 80
    assert a.snapshot().trial.bearing == b.snapshot().trial.bearing
    h = a.history()
    assert h.shape == (10, 45) and h.dtype == np.float32
    assert not h[:9].any() and 0.45 <= h[-1, 6] / 2 < 0.85
    np.testing.assert_array_equal(h, b.history())
    h.fill(1)
    np.testing.assert_array_equal(a.history(), b.history())
    with pytest.raises(ValueError):
        b.restore(a.snapshot())
    with pytest.raises(ValueError):
        a.reset("sham", 1, SEED)
    with pytest.raises(ValueError):
        a.run(1, -1)


def _export(name):
    actor = torch.jit.load(str(ROOT / "models/go2" / EXPORT[name]), map_location="cpu").eval()
    actor.reset()
    return actor


@torch.inference_mode()
def _action(actor, obs):
    out = actor(torch.tensor(obs, dtype=torch.float32).unsqueeze(0))
    return (out[0] if isinstance(out, tuple) else out)[0].numpy()


@pytest.mark.parametrize("name", EXPORT)
def test_reference_inference_pd_and_work(sims, name):
    # Independent export instance with observations from the XML's actual sensors.
    s, actor = sims[name], _export(name)
    s.reset("sham", 0, SEED)
    m = s.model
    d = mj.MjData(m)
    d.qpos[:] = s.data.qpos
    mj.mj_forward(m, d)
    last = np.zeros(12, "f")
    command = np.array([np.random.default_rng(SEED).uniform(0.45, 0.85), 0, 0], "f")
    assert m.opt.timestep == 0.002 and not m.actuator_ctrllimited.any()
    work = 0.0
    for tick in range(12):
        mj.mj_step1(m, d)
        obs = np.r_[
            d.sensor("imu_gyro").data * 0.25,
            -d.site("imu").xmat.reshape(3, 3)[2],
            command * [2, 2, 0.25],
            d.sensordata[:12] - HOME,
            d.sensordata[12:24] * 0.05,
            last,
        ].astype("f")
        np.testing.assert_array_equal(s.history()[-1], obs)
        last = _action(actor, obs)
        target = HOME + 0.25 * last
        for _ in range(10):
            pos = d.qpos[7:].copy()
            d.ctrl[:] = 20 * (target - pos) - 0.5 * d.qvel[6:]
            mj.mj_step(m, d)
            work += np.abs(d.ctrl * (d.qpos[7:] - pos)).sum()
        s.run(tick + 1)
        np.testing.assert_array_equal(s.history()[-1, 33:], last)
        np.testing.assert_array_equal(s.data.qpos, d.qpos)
        np.testing.assert_array_equal(s.data.qvel, d.qvel)
        assert s.metrics()["energy"] == pytest.approx(work, abs=1e-11)
    assert s.metrics()["steps"] == 120 and s.data.time == pytest.approx(0.24)


def _record(s):
    snap = s.snapshot()
    return (snap.integration, s.history(), s.metrics(), snap.memory, snap.parameters)


def _match(s, expected):
    state, history, metrics, memory, params = _record(s)
    np.testing.assert_array_equal(state, expected[0])
    np.testing.assert_array_equal(history, expected[1])
    assert metrics == expected[2]
    for name in EXPORT:
        assert torch.equal(memory[name], expected[3][name])
    for x, y in zip(params, expected[4]):
        np.testing.assert_array_equal(x, y)


def _ground(s):
    floor = s.model.geom("floor").id
    return [c for c in s.data.contact if floor in c.geom]


@pytest.mark.parametrize("kind", KINDS)
def test_effects_sham_and_changed_model_replay(sims, kind, monkeypatch):
    s = sims["cts"]
    s.reset("sham", 0, SEED)
    initial = s.snapshot()
    onset = s.metrics()["onset"]
    s.run(onset)
    before = _record(s)
    s.run(onset + 1)
    nominal = s.data.qvel.copy()
    assert _ground(s) and _ground(s)[0].friction[0] == pytest.approx(0.4)
    level = LEVELS[kind][2]
    s.reset(kind, level, SEED)
    s.run(onset)
    _match(s, before)
    assert _ground(s)
    base = s.model.body("base_link").id
    mass = s.model.body_subtreemass[base]
    forces = []
    step = mj.mj_step

    def observe(model, data):
        forces.append(data.xfrc_applied[base].copy())
        step(model, data)

    monkeypatch.setattr(mj, "mj_step", observe)
    s.run(onset + 1)
    assert not np.allclose(s.data.qvel, nominal)
    if kind in ("impulse", "force"):
        magnitude = level / 0.02 if kind == "impulse" else level
        np.testing.assert_allclose(np.linalg.norm(np.array(forces)[:, :2], axis=1), magnitude)
        assert not np.array(forces)[:, 2:].any()
    elif kind == "friction":
        assert _ground(s)
        assert all(c.friction[0] == pytest.approx(0.4 * (1 - level)) for c in _ground(s))
    elif kind == "payload":
        assert s.model.body_subtreemass[base] == pytest.approx(mass + level)
    elif kind == "actuator":
        assert np.linalg.norm(s.data.ctrl) > 0
        np.testing.assert_allclose(s.data.qfrc_actuator[6:], s.data.ctrl * (1 - level))
    elif kind == "support":
        assert not _ground(s)
        assert s.data.geom("floor").xpos[2] == -level
        assert s.data.qvel[2] < nominal[2] - 0.10
    shifted = s.snapshot()
    contact_forces = s.data.efc_force.copy()
    end = onset + (31 if kind == "force" else 12)
    s.run(end)
    if kind in ("impulse", "force"):
        duration = 10 if kind == "impulse" else 300
        assert np.count_nonzero(np.linalg.norm(forces, axis=1)) == duration
        assert not s.data.xfrc_applied.any()
    if kind == "support":
        assert _ground(s) and s.data.qpos[2] < 0.16
        assert s.metrics()["fall"] == -1  # clearance above the new plane
    after = _record(s)
    # Force a different live model, solver constants, history and scenario.
    s.reset("sham", 0, SEED)
    assert s.model.body_subtreemass[base] == pytest.approx(mass)
    for x, y in zip(s.snapshot().parameters, initial.parameters):
        np.testing.assert_array_equal(x, y)
    s.restore(shifted)
    np.testing.assert_array_equal(s.data.efc_force, contact_forces)
    s.run(end)
    _match(s, after)
    s.restore(initial)
    s.run(onset + 1)
    np.testing.assert_array_equal(s.data.qvel, nominal)


def test_every_action_respects_actuation_and_command_bounds(sims):
    s = sims["cts"]
    s.reset("sham", 0, SEED)
    s.run(12)
    anchor = s.snapshot()
    exports = {name: _export(name) for name in EXPORT}
    for index, group in enumerate(GROUPS):
        s.restore(anchor)
        s.run(13, index)
        executed_input, next_input = s.history()[-2:]
        actor = exports["moe" if group == "switch" else "cts"]
        actor.history = anchor.memory["cts"].clone()
        base_action = _action(actor, executed_input)
        residual = (next_input[33:] - base_action) * 0.25
        assert (np.abs(executed_input[6:9]) <= [2, 2, 0.5]).all()
        assert np.max(np.abs(residual)) <= 0.200001
        if group in ("command", "noop", "switch"):
            assert not residual.any()
        if group == "joint":
            assert np.any(residual)


@pytest.mark.parametrize("name", EXPORT)
def test_order_independent_branches_and_two_probes(sims, name):
    s = sims[name]
    s.reset("force", 65, SEED)
    s.run(185)
    uninterrupted = _record(s)
    s.reset("force", 65, SEED)
    s.run(85)
    anchor = s.snapshot()
    branches = {}
    for a in ("stop", "extend", "level", "switch", "noop"):
        s.restore(anchor)
        s.run(105, ACTIONS.index(a))
        branches[a] = _record(s)
        if a == "noop":
            s.run(135)
            assert s.metrics()["steps"] == 1350
            s.run(185)
            _match(s, uninterrupted)
    for a in reversed(branches):
        s.restore(anchor)
        s.run(92, ACTIONS.index(a))
        mid = s.snapshot()
        s.run(100)
        s.restore(mid)
        s.run(105)
        _match(s, branches[a])
        s.run(106, ACTIONS.index("catch"))
        np.testing.assert_array_equal(s.history()[-2, 33:], branches[a][1][-1, 33:])


@pytest.mark.parametrize("name", EXPORT)
def test_executed_action_and_switch_return(sims, name):
    s = sims[name]
    s.reset("sham", 0, SEED)
    s.run(85)
    snap = s.snapshot()
    base = _export(name)
    other = _export("moe" if name == "cts" else "cts")
    h = s.history()
    for obs in h[-6:-1]:
        _action(base, obs)
        _action(other, obs)
    raw = _action(base, h[-1])
    s.run(86, ACTIONS.index("extend"))
    np.testing.assert_array_equal(
        s.history()[-1, 33:], raw + np.tile([0, -0.4, 0.8], 4).astype("f")
    )
    s.restore(snap)
    s.run(100, ACTIONS.index("right"))
    np.testing.assert_allclose(s.history()[:-1, 7], -1.3)
    np.testing.assert_array_equal(s.history()[-1, 6:9], h[-1, 6:9])
    s.restore(snap)
    for tick in range(85, 102):
        # A continuously observing shadow actor provides a reference on return.
        obs = s.history()[-1]
        if tick > 85:
            raw = _action(base, obs)
        switched = _action(other, obs)
        s.run(tick + 1, ACTIONS.index("switch") if tick == 85 else 0)
        expected = switched if tick < 100 else raw
        np.testing.assert_array_equal(s.history()[-1, 33:], expected)


def test_window_score_and_absorbing_failure(sims):
    s = sims["cts"]
    s.reset("sham", 0, SEED)
    speed = s.snapshot().trial.speed
    s.run(85)
    s.run(110, ACTIONS.index("stop"))
    errors = []
    for end in range(111, 136):
        s.run(end)
        vel = s.data.body("base_link").xmat.reshape(3, 3).T @ s.data.qvel[:3]
        errors.append(math.hypot(vel[0] - speed, vel[1]))
    result = s.metrics()
    assert result["error"] == pytest.approx(np.mean(errors))
    assert result["survival"] == 1 and result["success"] == 1
    assert result["return"] == pytest.approx(1.25 - 0.1 * np.minimum(errors, 2).mean() - 0.02)
    # Tip the robot over in free space, then set it upright. Failure must stick.
    q = s.data.qpos.copy()
    s.data.qpos[2] = 1.0
    s.data.qpos[3:7] = [0, 1, 0, 0]
    s.run(136)
    s.data.qpos[:] = q
    s.run(185, ACTIONS.index("brace"))
    result = s.metrics()
    assert result["steps"] == 1850 and result["fall"] == 135
    assert result["tilt"] > 3 and result["survival"] == result["success"] == 0
    assert result["return"] == pytest.approx(-0.2 - 2 * 0.02)
