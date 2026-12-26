"""Matched closed-loop experiments on fresh courses. All methods inherit identical limits."""

import hashlib
import json
import multiprocessing as mp
import resource
import time
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from liteworld.cf.control import constrain, decide
from liteworld.cf.data import OUT, RAD, RUN, CourseSim, course, history_row, write
from liteworld.cf.model import inputs
from liteworld.cf.train import SEEDS
from liteworld.v2.control import Tracker, factory, guide, metric, table
from liteworld.v2.course import END

CASES = ["id", "mass", "slip", "weak", "noisy", "mixed"]
FIXED = ["B0", "Depth", "Guard", "B3", "B4", "V2-V", "V2-R", "Slow"]
LEARNED = ["ordinary", "direct", "latent", "hybrid", "unranked"]
SECOND = Path(".cache/cf/RoboGauge/resources/models/go2/go2_cts_max2_100k.pt")


def task(kind, seed):
    c = course(seed, {"mass": "id", "slip": "id", "weak": "id", "noisy": "rough"}.get(kind, kind))
    rng = np.random.default_rng(seed + 777)
    c.speed = rng.uniform(0.86, 0.99)
    p = list(c.physics)
    if kind == "mass":
        p[1] = rng.uniform(4.4, 5.7)
    if kind == "slip":
        p[0] = rng.uniform(0.085, 0.145)
    if kind == "weak":
        p[3] = rng.uniform(0.53, 0.7)
    if kind in ("mass", "weak", "slip"):
        c.push = np.sign(c.push) * rng.uniform(100, 170)
    c.physics = tuple(p)
    c.kind = kind
    return c


@lru_cache(None)
def simulator(robot):
    s = CourseSim()
    if robot == "cts100":
        assert (
            hashlib.sha256(SECOND.read_bytes()).hexdigest()
            == "9128cb63007bae3a120b47bb8f350b67f3b015c87a9686281d6c8f119fc203c7"
        )
        s.actor = torch.jit.load(str(SECOND), map_location="cpu").eval()
    return s


def trial(job, capture=None, *, scenario=None, controller=None):
    robot, kind, seed, method, fit, mode = job
    sim = simulator(robot)
    c = task(kind, seed) if scenario is None else scenario
    ref = np.array([c.speed, 0.0, 0.0])
    rng = np.random.default_rng(seed + 888)
    s = sim.begin(c)
    u = np.zeros(3)
    a = sim.action
    hist = deque(maxlen=10)
    images = deque(maxlen=10)
    tracker = Tracker()
    planner = controller if controller is not None else (
        factory(method, seed, 0.45, 0.25)
        if method in ["B3", "B4", "V2-V", "V2-R", "Guard"]
        else None
    )
    if planner:
        planner.radius = torch.from_numpy(RAD.astype("f"))
    if method.startswith("cem_"):
        from liteworld.cf.inside import Rescore

        planner = Rescore(factory("Guard", seed, 0.45, 0.25), method[4:], fit, mode)
    poses = [sim.d.qpos[:3].copy()]
    data = []
    for t in range(END):
        start = time.perf_counter()
        img = sim.depth(80)
        h = history_row(s, sim.d.qpos, sim.d.qvel, a, u)
        if kind == "noisy":
            h += (
                rng.normal(size=48)
                * np.r_[
                    [0.05, 0.05, 0.12, 0.025, 0.025, 0.15, 0.15, 0.01, 0.05],
                    np.full(12, 0.015),
                    np.full(12, 0.7),
                    np.zeros(15),
                ]
            )
            img = (img.astype(float) + rng.normal(size=img.shape) * 3).clip(0, 255).astype("uint8")
        hist.extend([h] * (1 if hist else 10))
        images.extend([img] * (1 if images else 10))
        pose = np.array([*sim.d.qpos[:2], np.arctan2(sim.rot[1, 0], sim.rot[0, 0])])
        obs = tracker.update(img, h[:9])
        base = guide(ref, pose, obs)
        risk = np.zeros(3)
        fallback = 0
        if method == "B0":
            cmd = ref
        elif method == "Depth":
            cmd = base
        elif method == "Slow":
            cmd = base - [0.36, 0, 0]
        elif method in ("B3", "B4"):
            cmd = planner.plan(h[:9], np.stack(hist), ref)
        elif planner:
            cmd, risk, _ = planner.plan(np.stack(hist), np.stack(images), ref, pose, obs)
        else:
            x = inputs(np.stack(hist), np.stack(images), np.array([9]))
            cmd, risk, fallback, _, _ = decide(method, fit, mode, x, ref, base, u, obs is not None)
        u = constrain(ref, cmd)
        dt = (time.perf_counter() - start) * 1000
        q = [sim.d.qpos.copy()]
        s, actions, tau, e = sim.advance(t, u, q.append)
        a = actions[-1]
        # Absolute joint work proxy integrated at the 50 Hz policy rate.
        work = np.abs(np.diff(np.stack(q)[:, 7:], axis=0) * tau.reshape(5, 10, 12).mean(1)).sum()
        poses.append(sim.d.qpos[:3].copy())
        data.append((s, e, u, base, risk, dt, fallback, work))
        if capture is not None:
            capture.append((q[1:], img, u, risk, s, e, base))
        if e[1]:
            break
    state, events, cmd, base, risk, dt, fb, work = map(np.array, zip(*data))
    r = metric(
        dict(
            state=state,
            events=events,
            u=cmd,
            poses=poses,
            task=c.record(),
            kind=kind,
            method=method,
            seed=seed,
        )
    )
    ticks = len(cmd)
    hits = np.flatnonzero(events[:, 1:].any(1))
    lead = []
    for j in [1, 2]:
        onset = np.flatnonzero(events[:, j])
        if onset.size:
            t = onset[0]
            ids = np.arange(max(0, t - 5), t + 1)
            alert = ids[risk[ids, j] >= 0.2]
            lead.append(float((t + 1 - alert[0]) * 0.1) if alert.size else 0.0)
        else:
            lead.append(None)
    r.update(
        robot=robot,
        fit=fit,
        mode=mode,
        fail_s=float((hits[0] + 1) * 0.1) if len(hits) else None,
        fall_lead=lead[0],
        contact_lead=lead[1],
        freq=float((np.linalg.norm(cmd - ref, axis=1) > 0.02).mean()),
        over_depth=float((np.linalg.norm(cmd - base, axis=1) > 0.02).mean()),
        fallback=int(fb.sum()),
        work_J=work.sum(),
        watts=work.sum() / (ticks * 0.1),
        slew=np.sqrt(np.mean(np.diff(cmd, axis=0) ** 2)),
        ms=dt.tolist(),
    )
    return r


def work(item):
    path, job = item
    write(path, trial(job))


def suite(tag, jobs, workers=4):
    torch.set_num_threads(1)
    folder = RUN / tag
    folder.mkdir(parents=True, exist_ok=True)
    items = [(folder / ("_".join(map(str, job)) + ".json"), job) for job in jobs]
    left = [a for a in items if not a[0].exists()]
    start = time.monotonic()
    if left:
        with mp.get_context("fork").Pool(workers) as pool:
            for i, _ in enumerate(pool.imap_unordered(work, left), 1):
                if i % 25 == 0:
                    print(tag, i, len(left), round(time.monotonic() - start, 1), flush=True)
        write(
            OUT / f"{tag}_time.json",
            dict(
                wall=time.monotonic() - start,
                workers=workers,
                cpu=sum(resource.getrusage(-1)[:2]),
                rss_mib=resource.getrusage(-1).ru_maxrss / 1024,
                new=len(left),
            ),
        )
    raw = [json.loads(p.read_text()) for p, j in items]
    rows = []
    for d in raw:
        row = d.copy()
        row["p50"], row["p95"] = np.percentile(row.pop("ms"), [50, 95])
        rows.append(row)
    table(OUT / f"{tag}_episodes.csv", rows)
    return raw


def jobs(group, mode="mean"):
    if group == "validation":
        return [
            ("cts150", k, s, m, 131 if m != "Depth" else 0, b)
            for s in range(810000, 810008)
            for k in ("weak", "mixed", "mass")
            for m, b in [
                ("Depth", "base"),
                ("hybrid", "mean"),
                ("hybrid", "chance"),
                ("hybrid", "tail"),
            ]
        ]
    if group == "transfer":
        return [
            ("cts100", k, s, m, f, mode if f else "base")
            for s in range(830000, 830012)
            for k in ("weak", "mixed", "slip")
            for m, f in [("B0", 0), ("Depth", 0), ("Guard", 0), ("ordinary", 131), ("hybrid", 131)]
        ]
    if group == "baselines":
        return [
            ("cts150", k, s, m, 0, "base")
            for s in range(820000, 820020)
            for k in CASES
            for m in FIXED
        ]
    assert group == "learned"
    return [
        ("cts150", k, s, m, f, mode)
        for s in range(820000, 820020)
        for k in CASES
        for f in SEEDS
        for m in LEARNED
    ]


def validate():
    rows = suite("validation", jobs("validation"))
    scores = {}
    for mode in ["mean", "chance", "tail", "base"]:
        sub = [r for r in rows if r["mode"] == mode]
        scores[mode] = float(
            np.mean(
                [
                    r["success"]
                    - 0.5 * r["fall"]
                    - 0.25 * r["collision"]
                    + 0.12 * r["effective_m"] / 4.1
                    - 0.1 * r["tracking"]
                    for r in sub
                ]
            )
        )
        print(
            mode,
            scores[mode],
            sum(r["success"] for r in sub),
            sum(r["fall"] for r in sub),
            sum(r["fallback"] for r in sub),
        )
    choice = max(["mean", "chance", "tail"], key=scores.get)
    write(OUT / "selection.json", dict(scores=scores, selected=choice))
