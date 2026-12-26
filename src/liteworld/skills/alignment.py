"""Post-selection test of teacher continuation mismatch. No fitting or tuning."""

import json
from copy import deepcopy

import numpy as np

from liteworld.skills.physical import RUN, write
from liteworld.skills.pool import (
    BANK,
    BASE,
    DATA,
    OUT,
    SIZES,
    Tracker,
    branch,
    constrain,
    factory,
    feature,
    history_row,
    parallel,
    pose,
    scenario,
    snap,
    system,
    table,
)


def replay(seed):
    path = RUN / "aligned" / f"{seed}.json"
    if path.exists():
        return
    with np.load(DATA / f"{seed}.npz") as f:
        ticks, y, x = f["t"].tolist(), f["y"], f["x"]
        state = [f[k] for k in ("integration", "memory", "last")]
    sim = system()
    c = scenario(seed)
    s = sim.begin(c)
    tr = Tracker()
    planner = factory("Guard", seed, 0.45, 0.25)
    ref = np.array([c.speed, 0.0, 0.0])
    history, anchors = [], {}
    u = np.zeros(3)
    for t in range(max(ticks) + 1):
        history.append(history_row(s, sim.d.qpos, sim.d.qvel, sim.action, u))
        hh = np.stack(history)[np.maximum(0, np.arange(t - 9, t + 1))]
        obs = tr.update(sim.depth(80), s)
        u = constrain(ref, planner.plan(hh, None, ref, pose(sim), obs)[0])
        if t in ticks:
            j = ticks.index(t)
            pack = snap(sim)
            for a, b in zip(pack, state):
                np.testing.assert_array_equal(a, b[j])
            np.testing.assert_array_equal(feature(hh, ref, u, obs), x[j])
            anchors[t] = (pack, s.copy(), deepcopy(tr), u.copy(), (deepcopy(planner), hh))
        if t < max(ticks):
            s, _, _, _ = sim.advance(t, u)
    rows = []
    for j, t in enumerate(ticks):
        pack, s, tr, u, continuation = anchors[t]
        for i, opt in enumerate(BANK):
            vals = branch(sim, t, pack, s, tr, u, opt, continuation)
            rows.append(
                dict(
                    seed=seed,
                    tick=t,
                    option=opt,
                    teacher=float(y[j, i, 0]),
                    utility=float(vals[0]),
                    teacher_bad=int(y[j, i, 1]),
                    bad=int(vals[1]),
                    teacher_save=int(y[j, i, 2]),
                    save=int(vals[2]),
                )
            )
    write(path, rows)


def alignment():
    (RUN / "aligned").mkdir(exist_ok=True, parents=True)
    ids = range(BASE[2], BASE[2] + SIZES[2])
    parallel(replay, ids, workers=3)
    rows = [row for k in ids for row in json.loads((RUN / "aligned" / f"{k}.json").read_text())]
    table(OUT / "alignment.csv", rows)
