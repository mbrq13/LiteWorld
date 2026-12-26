"""Privileged search on validation only. No training or controller imports this file."""

import multiprocessing as mp
from copy import deepcopy

import numpy as np
import torch

from liteworld.cf.data import OUT, commands, restore, snap
from liteworld.cf.trials import END, Tracker, constrain, guide, metric, simulator, table, task


def search(seed):
    sim = simulator("cts150")
    c = task("mixed", seed)
    ref = np.array([c.speed, 0.0, 0.0])
    s = sim.begin(c)
    tracker = Tracker()
    poses = [sim.d.qpos[:3].copy()]
    history = []

    def step(t, s, tr, override):
        obstacle = tr.update(sim.depth(80), s)
        pose = np.r_[sim.d.qpos[:2], np.arctan2(sim.rot[1, 0], sim.rot[0, 0])]
        base = guide(ref, pose, obstacle)
        u = base if override is None else override
        u = constrain(ref, u)
        s, _, _, e = sim.advance(t, u)
        return s, e, u

    for t in range(14):
        s, e, u = step(t, s, tracker, None)
        assert not e[1]
        history.append((s, e, u))
        poses.append(sim.d.qpos[:3].copy())
    packed = snap(sim)
    rows = []
    # Each candidate replaces Depth for 600 ms, then returns to that same policy.
    for j, override in enumerate([None, *commands(ref)]):
        restore(sim, 14, packed)
        obs = s.copy()
        tr = deepcopy(tracker)
        data = history.copy()
        q = poses.copy()
        for t in range(14, END):
            obs, e, u = step(t, obs, tr, override if t < 20 else None)
            data.append((obs, e, u))
            q.append(sim.d.qpos[:3].copy())
            if e[1]:
                break
        states, events, cmd = map(np.array, zip(*data))
        m = metric(
            dict(
                poses=q,
                state=states,
                events=events,
                u=cmd,
                task=c.record(),
                kind=c.kind,
                seed=seed,
                method="diagnostic",
            )
        )
        rows.append(
            dict(
                seed=seed,
                option=j,
                **{
                    k: m[k]
                    for k in (
                        "success",
                        "fall",
                        "collision",
                        "effective_m",
                        "x_m",
                        "tracking",
                        "time_capped",
                    )
                },
            )
        )
    winner = max(
        rows,
        key=lambda a: (a["success"], -a["fall"] - a["collision"], a["effective_m"], -a["tracking"]),
    )
    for r in rows:
        r["chosen"] = int(r is winner)
    return rows


def oracle():
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(2) as pool:
        rows = sum(pool.map(search, range(810000, 810008)), [])
    table(OUT / "validation_oracle.csv", rows)
