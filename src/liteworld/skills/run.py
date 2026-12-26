"""Online supervisor. No scenario metadata or countdown enters choose()."""

import json
import time
from collections import deque

import numpy as np

from liteworld.cf.trials import Tracker, constrain, factory, history_row, metric
from liteworld.recovery.control import Overlay
from liteworld.skills.learn import ARMS, SEEDS, policy, tag
from liteworld.skills.physical import OUT, RUN, parallel, regain, system, table, write
from liteworld.skills.pool import BANK, KINDS, feature, pose, scenario
from liteworld.skills.pulse import ACTIONS, pulse

FIXED = ["B0", "Guard", "V2-R", "V3", "V4", "analytic"]
EXTRA = ["height", "physical", "risk"]


class Switch:
    def __init__(self, method, seed):
        self.method = method
        self.a = self.i = self.cool = 0
        self.name = None
        if method in (*ARMS, *EXTRA):
            cfg = json.loads((OUT / "selection.json").read_text())
            self.name = tag(method if method in ARMS else "viable", seed, 160, cfg["mode"])
            self.threshold = cfg["threshold"]

    def choose(self, h, ref, base, obs):
        s = h[-1, :9]
        physical = s[7] < 0.245 or abs(s[1]) > 0.45 or np.linalg.norm(s[5:7]) > 2.5
        risk = gain = 0.0
        act = 0
        if self.name:
            p, g, r = policy(self.name, feature(h, ref, base, obs)[None])
            risk, gain = float(r[0]), float(g[0])
            trigger = {"height": s[7] < 0.26, "physical": physical, "risk": risk >= 0.25}.get(
                self.method, gain >= self.threshold
            )
            if trigger:
                act = BANK[p[0]]
        elif self.method == "analytic" and physical:
            act = 11 if abs(s[1]) > 0.45 else 1
        if self.cool:
            self.cool -= 1
        elif not self.a and act:
            self.a, self.i = act, 0
        option = self.a
        cmd = pulse(option, self.i, s, ref, base)
        fired = int(option != 0 and self.i == 0)
        if option:
            self.i += 1
            if self.i == ACTIONS[option][1]:
                self.a = 0
                self.cool = 3
        return cmd, option, fired, risk, gain


def episode(job, capture=None, task=None):
    robot, k, kind, m, fit = job
    c = scenario(k, kind) if task is None else task
    sim = system(robot)
    s = sim.begin(c)
    sim.detail = False
    ref = np.array([c.speed, 0.0, 0.0])
    plan = factory(m if m in ("B0", "V2-R") else "Guard", k, 0.45, 0.25)
    if m in ("V3", "V4"):
        plan = Overlay(plan, "prior" if m == "V3" else "active", 131, 1.0)
    switch = Switch(m, fit)
    hist, images = deque(maxlen=10), deque(maxlen=10)
    u = np.zeros(3)
    tr = Tracker()
    rows = []
    poses = [sim.d.qpos[:3].copy()]
    data = []
    invalid = 0
    for t in range(60):
        tic = time.perf_counter()
        img = sim.depth(80)
        h = history_row(s, sim.d.qpos, sim.d.qvel, sim.action, u)
        hist.extend([h] * (1 if t else 10))
        images.extend([img] * (1 if t else 10))
        obs = tr.update(img, s)
        hh = np.stack(hist)
        base = (
            ref
            if plan is None
            else constrain(ref, plan.plan(hh, np.stack(images), ref, pose(sim), obs)[0])
        )
        u, opt, fired, risk, gain = switch.choose(hh, ref, base, obs)
        dt = (time.perf_counter() - tic) * 1000
        q = [sim.d.qpos.copy()]
        s, actions, tau, e = sim.advance(t, u, q.append)
        if not np.isfinite(actions).all() or sim.d.warning.number.any():
            # Do not interpret MuJoCo zero-control fallback as recovery.
            invalid = t + 1
            assert any(row["legacy"] for row in rows), (job, t)
            break
        work = np.abs(np.diff(np.stack(q)[:, 7:], axis=0) * tau.reshape(5, 10, 12).mean(1)).sum()
        r = sim.measurements(s, tau, e)
        r.update(
            option=ACTIONS[opt][0],
            active=int(opt != 0),
            fired=fired,
            risk=risk,
            gain=gain,
            work=work,
            ms=dt,
            err=((s[:3] - ref) ** 2) @ [1.0, 1.0, 0.4],
        )
        rows.append(r)
        data.append((s, e, u))
        poses.append(sim.d.qpos[:3].copy())
        if capture is not None:
            capture.append((sim.d.qpos.copy(), r))

    def a(key):
        return np.array([r[key] for r in rows])

    n = int(np.where(np.r_[a("legacy"), 1])[0][0]) + 1
    n = min(n, len(rows))
    state, events, cmd = map(np.asarray, zip(*data[:n]))
    out = metric(
        dict(
            state=state,
            events=events,
            u=cmd,
            poses=poses[: n + 1],
            task=c.record(),
            kind=kind,
            seed=k,
            method=m,
        )
    )
    impact = c.impact
    t = next((j for j in range(impact, len(rows)) if rows[j]["unstable"]), None) if c.push else None
    g = regain(rows, t) if t is not None else None
    vx = np.r_[a("err"), np.full(60 - len(rows), ref[0] ** 2)]
    return dict(
        **out,
        robot=robot,
        fit=fit,
        invalid=invalid,
        force=c.push,
        body=int(a("body").any()),
        limb=int(a("limb").any()),
        barrier_full=int(a("barrier").any()),
        tip=int(a("tip").any()),
        low=int(a("low").any()),
        persistent=int(any(a("legacy")[i : i + 5].all() for i in range(len(rows) - 4))),
        sustained=int(not invalid and regain(rows[-5:], 0) is not None),
        challenged=int(t is not None),
        recovered=int(g is not None),
        duration=g * 0.1 if g else None,
        before=np.sqrt(vx[:impact].mean()),
        during=np.sqrt(vx[impact : impact + 5].mean()),
        after=np.sqrt(vx[impact + 5 :].mean()),
        work=a("work").sum(),
        sat=a("saturation").mean(),
        slew=np.sqrt(np.mean(np.diff(np.array([z[2] for z in data]), axis=0) ** 2)),
        active=a("active").mean(),
        switches=int(a("fired").sum()),
        p50=np.median(a("ms")),
        p95=np.percentile(a("ms"), 95),
    )


def record(job):
    return RUN / "checked" / ("_".join(map(str, job)) + ".json")


def one(job):
    if not record(job).exists():
        write(record(job), episode(job))


def jobs(stage):
    transfer = stage == "transfer"
    ids = range(1060000, 1060012) if transfer else range(1050000, 1050020)
    methods = {
        "transfer": ["Guard", "V2-R", "viable"],
        "baseline": FIXED,
        "skills": [*ARMS, *EXTRA],
    }[stage]
    return [
        ("cts100" if transfer else "cts150", k, kind, m, f)
        for k in ids
        for kind in KINDS
        for m in methods
        for f in (
            SEEDS
            if m in ARMS and not transfer
            else [131 if m in ARMS or m in EXTRA or m in ("V3", "V4") else 0]
        )
    ]


def run(stage):
    items = jobs(stage)
    parallel(one, items)
    table(OUT / (stage + ".csv"), [json.loads(record(j).read_text()) for j in items])
