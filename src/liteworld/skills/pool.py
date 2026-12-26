"""Counterfactual option demonstrations with a causal observation boundary."""

import hashlib
import json
from copy import copy, deepcopy

import numpy as np

from liteworld.cf.trials import Tracker, constrain, factory, guide, history_row
from liteworld.skills.physical import (
    DATA,
    OUT,
    course,
    parallel,
    regain,
    restore,
    snap,
    system,
    table,
)
from liteworld.skills.pulse import pulse

BANK = [0, 1, 13, 9, 10, 15, 16, 11]
KINDS = ["support", "traction", "mixed", "id"]
BASE = [1020000, 1030000, 1040000]
SIZES = [160, 32, 48]


def scenario(k, kind=None):
    if kind is None:
        kind = ["support", "traction", "mixed", "traction", "mixed", "id"][k % 6]
    c = course(k, kind)
    rng = np.random.default_rng([k, 516])
    if kind == "id":
        c.push = 0.0
        c.physics = (1.0, 0.0, 1.0, 1.0, 0.0)
    else:
        c.change = int(rng.integers(12, 21))
        c.impact = int(rng.integers(30, 40))
        if k >= 1050000:
            c.push = (-1 if k % 2 else 1) * (110.0 if (k // 2) % 2 == 0 else 190.0)
            if kind in ("traction", "mixed"):
                mu, kg, inertia, g, _ = c.physics
                c.physics = (mu * 0.82, kg + 0.5, inertia, g * 0.96, 0.0)
                c.change = 10
                c.impact = 41
    return c


def pose(sim):
    return np.r_[sim.d.qpos[:2], np.arctan2(sim.rot[1, 0], sim.rot[0, 0])]


def feature(h, ref, base, obs):
    return np.r_[h[[0, 5, 9]].ravel(), ref, base, [4.0, 0.0, 0.0] if obs is None else obs].astype(
        "f"
    )


def branch(sim, t, pack, state, tracker, base, idx, continuation=None):
    restore(sim, t, pack)
    s = state.copy()
    tr = deepcopy(tracker)
    ref = np.array([sim.task.speed, 0.0, 0.0])
    rows = []
    x = sim.d.qpos[0]
    if continuation is not None:
        planner, hh = continuation
        planner = copy(planner)
        planner.gen = deepcopy(planner.gen)
    prev = base
    effort = []
    shock = []
    tracking = []
    sim.detail = True
    for j in range(16):
        if j and continuation is None:
            obs = tr.update(sim.depth(32), s)
            base = constrain(ref, guide(ref, pose(sim), obs))
        elif j:
            obs = tr.update(sim.depth(80), s)
            h = history_row(s, sim.d.qpos, sim.d.qvel, sim.action, prev)
            hh = np.vstack([hh[1:], h])
            base = constrain(ref, planner.plan(hh, None, ref, pose(sim), obs)[0])
        u = pulse(idx, j, s, ref, base)
        q = sim.d.qpos[7:].copy()
        s, actions, tau, e = sim.advance(t + j, u)
        assert np.isfinite(actions).all() and not sim.d.warning.number.any(), (
            sim.task.seed,
            t,
            j,
            idx,
        )
        r = sim.measurements(s, tau, e)
        rows.append(r)
        effort.append(np.abs((sim.d.qpos[7:] - q) * tau.mean(0)).sum())
        shock.append(np.sum((u - prev) ** 2))
        tracking.append(np.linalg.norm(s[:3] - ref))
        prev = u
    sim.detail = False
    bad = any(r["legacy"] or r["barrier"] or r["body"] for r in rows)
    stable = regain(rows[-5:], 0) is not None
    dx = sim.d.qpos[0] - x
    recover = stable and not bad and dx > 0.64 * ref[0]
    cost = np.mean([r["unstable"] + 0.5 * r["limb"] + 0.0003 * min(r["peak"], 1000) for r in rows])
    value = (
        1.2 * recover
        - 1.5 * bad
        + 0.37 * min(dx, 1.6)
        - 0.55 * cost
        - 0.002 * np.mean(effort)
        - 0.1 * np.mean(shock)
        - 0.15 * np.mean(tracking[-6:])
        - 0.025 * (idx != 0)
    )
    return [value, bad, recover, dx, stable, cost, np.mean(effort)]


def collect(k):
    path = DATA / f"{k}.npz"
    if path.exists():
        return
    sim = system()
    c = scenario(k)
    s = sim.begin(c)
    ref = np.array([c.speed, 0.0, 0.0])
    u = np.zeros(3)
    tr = Tracker()
    planner = factory("Guard", k, 0.45, 0.25)
    history = []
    events = []
    records = []
    for t in range(50):
        h = history_row(s, sim.d.qpos, sim.d.qvel, sim.action, u)
        history.append(h)
        hh = np.stack(history)[np.maximum(0, np.arange(t - 9, t + 1))]
        obs = tr.update(sim.depth(80), s)
        u = constrain(ref, planner.plan(hh, None, ref, pose(sim), obs)[0])
        records.append((snap(sim), s.copy(), deepcopy(tr), u.copy(), feature(hh, ref, u, obs)))
        s, _, _, e = sim.advance(t, u)
        events.append(e)
        if e[1:].any():
            break
    rng = np.random.default_rng([k, 33])
    n = len(records)
    incident = np.where(np.any(events, axis=1))[0]
    first = incident[0] if len(incident) else c.impact
    selected = []
    for j in [
        rng.integers(0, 6),
        rng.integers(6, 11),
        first - 1,
        first - 7,
        c.impact + 1,
        rng.integers(10, n),
    ]:
        choices = np.setdiff1d(np.arange(n), selected)
        selected.append(int(choices[np.argmin(abs(choices - j))]))
    xs = []
    ys = []
    meta = []
    snapshots = []
    for t in selected:
        pack, state, tr, u, x = records[t]
        xs.append(x)
        snapshots.append(pack)
        meta.append(
            dict(
                t=t,
                state=state.tolist(),
                obs=tr.obstacle.tolist() if tr.obstacle is not None else None,
                age=tr.age,
                base=u.tolist(),
            )
        )
        ys.append([branch(sim, t, pack, state, tr, u, i) for i in BANK])
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            x=xs,
            y=np.array(ys, "f"),
            task=json.dumps(c.record()),
            events=events,
            t=selected,
            meta=json.dumps(meta),
            **dict(zip(["integration", "memory", "last"], map(np.stack, zip(*snapshots)))),
        )
    tmp.replace(path)


def generate(stage):
    full = stage == "full"
    ids = [
        base + j
        for base, n in zip(BASE, SIZES)
        if full or base != BASE[2]
        for j in range(n if full else 32)
    ]
    parallel(collect, ids)
    rows = []
    for k in ids:
        p = DATA / f"{k}.npz"
        with np.load(p) as d:
            y = d["y"]
            assert y.shape == (6, len(BANK), 7) and np.isfinite(y).all() and len(set(d["t"])) == 6
            rows.append(
                dict(
                    seed=k,
                    kind=json.loads(str(d["task"]))["kind"],
                    ticks=4 + len(d["events"]) + 6 * len(BANK) * 16,
                    recoverable=int((y[:, 0, 1] * y[:, :, 2].max(1)).sum()),
                    sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                )
            )
    table(OUT / (stage + ".csv"), rows)
