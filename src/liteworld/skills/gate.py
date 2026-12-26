"""Candidate feedback skills and privileged, receding physical search."""

import json

import numpy as np

from liteworld.cf.control import constrain
from liteworld.cf.data import course, restore, snap
from liteworld.skills.physical import OUT, RUN, parallel, regain, system, table, write

KINDS = ("support", "traction", "mixed")
OPTIONS = ("hold", "brake", "drive", "left", "right", "catch", "damp")


def command(option, s, ref, base):
    if option == "hold":
        return base.copy()
    # Match lateral body motion to place new support, then damp yaw.
    delta = {
        "brake": (-0.36, 0, 0),
        "drive": (0.36, 0, 0),
        "left": (-0.10, 0.58, 0),
        "right": (-0.10, -0.58, 0),
        "catch": (np.clip(s[0] - ref[0], -0.32, 0.32), 0.85 * s[1] - 0.10 * s[5], -0.45 * s[2]),
        "damp": (-0.24, -0.65 * s[1] + 0.08 * s[5], -0.45 * s[2]),
    }[option]
    return constrain(ref, base + delta)


def residual(sim):
    from liteworld.controllers.base import HOME

    # Bound incremental target, slew and velocity exposure. Preserve raw gait memory.
    u = sim.joint
    if sim.sign:
        desired = np.tile([0, -0.06, 0.12], 4) * np.clip((0.32 - sim.height) / 0.1, 0, 1) * sim.sign
        desired[abs(sim.d.qvel[6:]) > 16] = 0.0
        u += np.clip(desired - u, -0.025, 0.025)
        q = HOME + 0.25 * sim.action
        lo, hi = sim.m.jnt_range[1:].T
        return np.clip(q + u, np.minimum(q, lo), np.maximum(q, hi)) - q
    return np.zeros(12)


def search(k):
    path = RUN / "gate" / f"{k}.json"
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
    if not e[1:].any():
        write(path, rows)
        return
    end = i + 1

    def reset(t, pack, s, sign=0):
        restore(sim, t, pack)
        sim.height = float(s[7])
        sim.joint = np.zeros(12)
        sim.sign = sign
        sim.target_residual = (lambda: residual(sim)) if sign else None

    def play(start, s, n, option, mpc=0):
        log = []
        x = sim.d.qpos[0]
        for j in range(n):
            tick = start + j
            if mpc and j % 3 == 0:
                p = snap(sim)
                votes = []
                for opt in ("hold", "brake", "drive", "catch", "damp"):
                    reset(tick, p, s)
                    r = play(tick, s, mpc, opt)
                    votes.append(r["score"])
                reset(tick, p, s)
                option = ("hold", "brake", "drive", "catch", "damp")[int(np.argmax(votes))]
            a = command(option, s, ref, ref)
            s, _, tau, e = sim.advance(tick, a)
            log.append(sim.measurements(s, tau, e))
        dx = float(sim.d.qpos[0] - x)
        bad = any(r["body"] or r["legacy"] or r["barrier"] for r in log)
        stable = regain(log[-5:], 0) is not None
        score = dx - 0.6 * sum(r["unstable"] for r in log) / n - 2.0 * bad + 0.3 * stable
        return dict(
            saved=int(not bad and stable and dx >= 0.04 * n * ref[0]),
            dx=dx,
            score=score,
            violation=int(bad),
            stable=int(stable),
        )

    for lead in (1, 6, 10):
        t = end - lead
        if t < 0:
            continue
        pack, s = trace[t]
        for opt in (*OPTIONS, "extend", "flex", "mpc3", "mpc8"):
            sign = {"extend": 1, "flex": -1}.get(opt, 0)
            reset(t, pack, s, sign)
            r = play(
                t,
                s,
                lead + 6,
                opt if opt in OPTIONS else "hold",
                int(opt[-1]) if opt.startswith("mpc") else 0,
            )
            rows.append(dict(seed=k, kind=c.kind, end=end, lead=lead, method=opt, **r))
        reset(t, pack, s)
        assert play(t, s, lead + 6, "hold")["dx"] == rows[-11]["dx"]
    write(path, rows)


def gate():
    (RUN / "gate").mkdir(parents=True, exist_ok=True)
    ids = range(1010000, 1010036)
    parallel(search, ids)
    rows = [r for k in ids for r in json.loads((RUN / "gate" / f"{k}.json").read_text())]
    table(OUT / "gate.csv", rows)
    out = []
    for lead in (1, 6, 10):
        g = [r for r in rows if r["lead"] == lead]

        def wins(names):
            return {r["seed"] for r in g if r["saved"] and r["method"] in names}

        nom = wins(["hold"])
        const = wins(OPTIONS[1:5])
        feedback = wins(OPTIONS[5:])
        joint = wins(["extend", "flex"])
        cmd = const | feedback
        out.append(
            dict(
                lead=lead,
                n=len(g) // 11,
                hold=len(nom),
                constant=len(const),
                feedback=len(feedback),
                joint=len(joint),
                commands=len(cmd),
                additional=len(cmd - nom),
                unique_joint=len(joint - cmd - nom),
                mpc3=len(wins(["mpc3"])),
                mpc8=len(wins(["mpc8"])),
            )
        )
    print(out, flush=True)
    table(OUT / "gate_summary.csv", out)
