import json

import numpy as np

from liteworld.skills.gate import (
    KINDS,
    OPTIONS,
    OUT,
    RUN,
    command,
    constrain,
    course,
    parallel,
    regain,
    restore,
    snap,
    system,
    table,
    write,
)

ACTIONS = [("hold", 0)] + [(o, d) for d in (4, 7, 10) for o in OPTIONS[1:]]


def pulse(index, i, s, ref, base):
    o, d = ACTIONS[index]
    if i >= d:
        return base.copy()
    u = command(o, s, ref, base)
    if o in ("left", "right", "brake", "drive"):
        u = constrain(ref, u + [0, -0.15 * s[1], -0.45 * s[2]])
    return u


def case(k):
    path = RUN / "pulse" / f"{k}.json"
    if path.exists():
        return
    sim = system()
    c = course(k, KINDS[k % 3])
    s = sim.begin(c)
    ref = np.array([c.speed, 0.0, 0.0])
    trace = []
    rows = []
    for i in range(60):
        trace.append((snap(sim), s.copy()))
        s, _, _, e = sim.advance(i, ref)
        if e[1:].any():
            break
    if e[1:].any():
        for lead in (1, 6, 10):
            t = i + 1 - lead
            if t < 0:
                continue
            packed, initial = trace[t]
            for a, (o, d) in enumerate(ACTIONS):
                restore(sim, t, packed)
                s = initial
                x = sim.d.qpos[0]
                log = []
                for j in range(lead + 6):
                    s, _, tau, e = sim.advance(t + j, pulse(a, j, s, ref, ref))
                    log.append(sim.measurements(s, tau, e))
                dx = sim.d.qpos[0] - x
                ok = not any(r["legacy"] or r["barrier"] or r["body"] for r in log)
                saved = int(
                    ok and regain(log[-5:], 0) is not None and dx >= 0.04 * (lead + 6) * ref[0]
                )
                rows.append(
                    dict(
                        seed=k,
                        kind=c.kind,
                        lead=lead,
                        a=a,
                        option=o,
                        duration=d,
                        saved=saved,
                        dx=dx,
                    )
                )
    write(path, rows)


def gate():
    (RUN / "pulse").mkdir(parents=True, exist_ok=True)
    ids = range(1011000, 1011036)
    parallel(case, ids)
    rows = [r for k in ids for r in json.loads((RUN / "pulse" / f"{k}.json").read_text())]
    table(OUT / "pulse.csv", rows)
    for lead in (1, 6, 10):
        a = [r for r in rows if r["lead"] == lead]
        saved = {r["seed"] for r in a if r["saved"]}
        print(lead, len(a) // len(ACTIONS), len(saved), flush=True)
