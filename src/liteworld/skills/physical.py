"""Contact instrumentation and post-incident continuation, separate from V1–V4."""

import csv
import json
import multiprocessing as mp
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from liteworld.cf.data import ROOT, CourseSim, course, restore, snap, write
from liteworld.cf.trials import SECOND
from liteworld.v2.diagnostics import table

OUT = Path("results/skills")
RUN = Path("runs/skills")
DATA = Path("datasets/skills")


class Lab(CourseSim):
    def begin(self, c):
        self.codes = None
        self.detail = False
        s = super().begin(c)
        m = self.m
        # 1 ground, 2 barrier, 3 foot, 4 limb, 5 trunk
        ids = m.geom_bodyid
        code = np.where(ids == 0, 1, np.where(ids == 1, 5, 4))
        feet = (
            (ids > 0)
            & (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
            & np.isclose(m.geom_size[:, 0], 0.022)
        )
        assert feet.sum() == 4
        code[feet] = 3
        if self.barrier >= 0:
            code[self.barrier] = 2
        self.codes = code
        return s

    def observe_contact(self, d):
        if self.codes is None:
            return
        self.samples += 1
        feet = 0
        for i, pair in enumerate(d.contact.geom):
            a, b = self.codes[pair[0]], self.codes[pair[1]]
            if a > b:
                a, b = b, a
            if a == 2:
                self.hit = True
            if a > 2 or b < 3:
                continue
            if b == 5:
                self.body = True
            if b == 4:
                self.limb = True
            if b == 3 and a == 1:
                feet += 1
            if self.detail and self.samples % 5 == 1:
                wrench = np.empty(6)
                mj.mj_contactForce(self.m, d, i, wrench)
                self.peak = max(self.peak, float(wrench[0]))
                if a == 1 and b == 3 and wrench[0] > 1:
                    bid = self.m.geom_bodyid[max(pair, key=lambda j: self.codes[j])]
                    contact = d.contact[i]
                    jac = np.empty((3, self.m.nv))
                    mj.mj_jac(self.m, d, jac, None, contact.pos, bid)
                    self.slips.append(
                        float(np.linalg.norm((contact.frame.reshape(3, 3) @ (jac @ d.qvel))[1:]))
                    )
        self.support += feet > 0

    def advance(self, t, u, capture=None):
        self.samples = self.support = 0
        self.body = self.limb = False
        self.slips = []
        self.peak = 0.0
        return super().advance(t, u, capture)

    def measurements(self, s, tau, e):
        q = self.d.qpos[7:]
        lo, hi = self.m.jnt_range[1:].T
        return dict(
            x=float(self.d.qpos[0]),
            y=float(self.d.qpos[1]),
            height=float(s[7]),
            vertical=float(self.rot[2, 2]),
            omega=float(np.linalg.norm(s[5:7])),
            vx=float(s[0]),
            support=self.support / 50,
            body=int(self.body),
            limb=int(self.limb),
            barrier=int(e[2]),
            low=int(s[7] < 0.145),
            tip=int(self.rot[2, 2] < 0.55),
            legacy=int(e[1]),
            unstable=int(e[0]),
            slip=float(np.mean(self.slips)) if self.slips else None,
            peak=self.peak,
            saturation=float((abs(tau) >= 0.99 * self.bound * self.gain).mean()),
            joint_limit=int(np.any((q < lo) | (q > hi))),
            speed=float(abs(self.d.qvel[6:]).max()),
        )


@lru_cache(None)
def system(robot="cts150"):
    s = Lab()
    if robot == "cts100":
        import hashlib

        assert (
            hashlib.sha256(SECOND.read_bytes()).hexdigest()
            == "9128cb63007bae3a120b47bb8f350b67f3b015c87a9686281d6c8f119fc203c7"
        )
        s.actor = torch.jit.load(str(SECOND), map_location="cpu").eval()
    return s


def stable(r):
    return not (r["unstable"] or r["body"] or r["limb"] or r["barrier"]) and r["support"] >= 0.3


def regain(rows, start):
    for t in range(start + 4, len(rows)):
        w = rows[t - 4 : t + 1]
        if all(map(stable, w)) and w[-1]["x"] - w[0]["x"] >= 0.10:
            return t + 1 - start
    return None


def replay(seed):
    p = RUN / "audit" / f"{seed}.json"
    if p.exists():
        return
    sim = system()
    with np.load(ROOT / "test" / f"{seed}.npz") as f:
        h, y, times, events = (f[k] for k in ["h", "y", "t", "events"])
    sim.begin(course(seed))
    sim.detail = True
    ref = np.array([sim.task.speed, 0.0, 0.0])
    prefix = []
    states = []
    poses = []

    def tick(t, a):
        s, _, tau, e = sim.advance(t, a)
        return sim.measurements(s, tau, e)

    for t, u in enumerate(h[1:, -3:]):
        states.append(snap(sim))
        prefix.append(tick(t, u))
        poses.append(sim.d.qpos.copy())
        assert prefix[-1]["barrier"] == events[t, 2]
    rows = []
    for j, t in enumerate(times.tolist()):
        if not y[j, 0, :, 10:12].any():
            continue
        restore(sim, t, states[t])
        trace = prefix[:t]
        q = poses[:t]
        end = t + 1 + int(np.where(y[j, 0, :, 10:12].any(1))[0][0])
        for i in range(t, max(60, end + 15)):
            trace.append(tick(i, ref))
            q.append(sim.d.qpos.copy())
        r = trace[end - 1]
        assert r["legacy"] == y[j, 0, end - t - 1, 10] and r["barrier"] == y[j, 0, end - t - 1, 11]
        prior = int(any(x["barrier"] for x in trace[:t]))
        window = trace[end : end + 15]
        g = regain(trace[: end + 15], end)
        tag = f"{seed}_{t}"
        np.savez_compressed(DATA / "audit" / (tag + ".npz"), q=q, trace=json.dumps(trace))
        rows.append(
            dict(
                seed=seed,
                tick=t,
                end=end,
                prior=prior,
                **r,
                first_contact=next((i for i, z in enumerate(trace) if z["barrier"]), None),
                contact_ticks=sum(x["barrier"] for x in trace[:t]),
                any_body=int(any(x["body"] for x in trace)),
                any_limb=int(any(x["limb"] for x in trace)),
                recovery_s=g / 10 if g else None,
                stable_end=int(regain(window[-5:], 0) is not None),
                continued_m=window[-1]["x"] - r["x"],
                clear_end=1 - window[-1]["legacy"],
                continued_contact=sum(x["barrier"] for x in window),
            )
        )
    write(p, rows)


def audit():
    for root in [RUN, DATA]:
        (root / "audit").mkdir(parents=True, exist_ok=True)
    with open("results/recovery/incidents.csv") as f:
        seeds = sorted({int(r["seed"]) for r in csv.DictReader(f)})
    parallel(replay, seeds)
    rows = [r for k in seeds for r in json.loads((RUN / "audit" / f"{k}.json").read_text())]
    assert len(rows) == 123 and sum(r["prior"] for r in rows) == 67
    table(OUT / "audit.csv", rows)


def parallel(fn, jobs, workers=4):
    import time

    start = time.monotonic()
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(fn, jobs), 1):
            if i % 10 == 0:
                print(i, len(jobs), round(time.monotonic() - start, 2), flush=True)
