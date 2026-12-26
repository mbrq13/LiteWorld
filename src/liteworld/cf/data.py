"""Matched potential outcomes. Privileged state is only used in the collector."""

import json
import multiprocessing as mp
import resource
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from liteworld.controllers.base import LIMIT
from liteworld.data.episodes import history_row
from liteworld.env.go2 import NOMINAL
from liteworld.v2.course import CourseSim, course
from liteworld.v2.data import write

ROOT = Path("datasets/cf")
OUT = Path("results/cf")
RUN = Path("runs/cf")
H = 6
RAD = np.array([0.36, 0.65, 0.54])
DELTAS = np.array(
    [
        [0, 0, 0],
        [-0.36, 0, 0],
        [0.32, 0, 0],
        [-0.1, 0.59, 0],
        [-0.1, -0.59, 0],
        [0, 0, 0.49],
        [0, 0, -0.49],
        [-0.32, 0.32, 0.22],
        [-0.32, -0.32, -0.22],
    ]
)
SPEC = mj.mjtState.mjSTATE_INTEGRATION
SIM = None


def commands(ref):
    return np.clip(ref + DELTAS, -LIMIT, LIMIT)


def snap(sim):
    x = np.empty(mj.mj_stateSize(sim.m, SPEC))
    mj.mj_getState(sim.m, sim.d, x, SPEC)
    return x, sim.actor.history.detach().cpu().numpy().copy(), sim.action.copy()


def restore(sim, t, packed):
    x, memory, last = packed
    sim.set_physics(sim.task.physics if t > sim.task.change else NOMINAL)
    mj.mj_setState(sim.m, sim.d, x, SPEC)
    sim.actor.history = torch.from_numpy(memory.copy())
    sim.action = last.copy()


def rollout(sim, t, packed, u, ref):
    restore(sim, t, packed)
    p = sim.d.qpos[:2].copy()
    y = np.zeros((H, 15), np.float32)
    for i in range(H):
        s, _, _, e = sim.advance(t + i, u)
        y[i] = np.r_[s, e, sim.d.qpos[:2] - p, 1]
        if e[1]:
            break
    return y


def collect(job):
    global SIM
    split, seed = job
    path = ROOT / split / f"{seed}.npz"
    if path.exists():
        return
    if SIM is None:
        SIM = CourseSim()
    sim = SIM
    rng = np.random.default_rng(seed + 10000)
    c = course(seed)
    s = sim.begin(c)
    ref = np.array([c.speed, 0.0, 0.0])
    hist = [history_row(s, sim.d.qpos, sim.d.qvel, sim.action, np.zeros(3))]
    images = []
    states = []
    events = []
    for t in range(54):
        images.append(sim.depth(80))
        states.append(snap(sim))
        if t % 9 == 0:
            u = commands(ref)[rng.choice([0, 0, 0, 1, 2, 3, 4, 5, 6])]
        s, a, _, e = sim.advance(t, u)
        hist.append(history_row(s, sim.d.qpos, sim.d.qvel, a[-1], u))
        events.append(e)
        if e[1]:
            break
    ticks = np.arange(len(states))
    uni = rng.choice(ticks, 4, replace=False)
    near = np.unique(np.r_[np.where(np.any(events, 1))[0], c.change, c.impact])
    pool = np.setdiff1d(ticks, uni)
    w = 0.05 + np.any(((near[:, None] - pool) >= 0) & ((near[:, None] - pool) < H), axis=0)
    focus = rng.choice(pool, 4, p=w / w.sum(), replace=False)
    idx = np.r_[uni, focus]
    us = []
    ys = []
    for t in idx:
        options = commands(ref)[np.r_[0, 1, 2, 3, 4, rng.integers(5, 9)]]
        us.append(options)
        ys.append([rollout(sim, t, states[t], u, ref) for u in options])
        if t == idx[0]:
            np.testing.assert_array_equal(ys[0][0], rollout(sim, t, states[t], options[0], ref))
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            task=json.dumps(c.record()),
            t=idx,
            h=hist,
            d=images,
            events=events,
            u=us,
            y=ys,
            **dict(
                zip(
                    ["integration", "memory", "last"], map(np.stack, zip(*[states[t] for t in idx]))
                )
            ),
        )
    tmp.replace(path)


def audit(jobs):
    y = []
    prefix = 0
    size = 0
    unique = set()
    for split, seed in jobs:
        p = ROOT / split / f"{seed}.npz"
        with np.load(p) as d:
            c = json.loads(str(d["task"]))
            assert seed == c["seed"] and tuple(c["physics"]) not in unique
            unique.add(tuple(c["physics"]))
            assert len(set(d["t"])) == 8 and np.max(abs(d["u"] - [c["speed"], 0, 0]) - RAD) < 1e-6
            a = d["y"]
            assert (
                a.shape == (8, 6, H, 15)
                and np.isfinite(a).all()
                and (np.diff(a[..., 14], axis=2) <= 0).all()
            )
            y.append(a)
            prefix += len(d["events"])
            size += p.stat().st_size
    y = np.stack(y)
    z = dict(
        episodes=len(jobs),
        anchors=len(jobs) * 8,
        bytes=size,
        prefix_ticks=prefix,
        branch_ticks=int(y[..., 14].sum()),
    )
    for name, sub in [("uniform", y[:, :4]), ("focused", y[:, 4:])]:
        ev = sub[..., 9:12].max(-2)
        fail = ev[..., 1:].max(-1)
        z[name] = dict(
            event_rates=ev.mean((0, 1, 2)).tolist(),
            mixed=int((np.ptp(fail, -1) > 0).sum()),
            nominal_fail=int(fail[:, :, 0].sum()),
            oracle_fail=int(fail.min(-1).sum()),
            unavoidable_in_bank=int(fail.min(-1).sum()),
        )
    return z


def generate(stage, workers=4):
    torch.set_num_threads(1)
    jobs = []
    for split, base, n in [
        ("train", 710000, 63 if stage == "pilot" else 625),
        ("val", 720000, 64),
        ("test", 730000, 80),
    ]:
        if stage == "pilot" and split != "train":
            continue
        (ROOT / split).mkdir(parents=True, exist_ok=True)
        jobs.extend((split, base + i) for i in range(n))
    jobs.sort(key=lambda j: j[0] != "val")
    start = time.monotonic()
    with mp.get_context("fork").Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(collect, jobs), 1):
            if i % 20 == 0:
                print(i, round(time.monotonic() - start, 2), flush=True)
    result = {k: audit([x for x in jobs if x[0] == k]) for k in sorted(set(j[0] for j in jobs))}
    result.update(
        wall=time.monotonic() - start, cpu=sum(resource.getrusage(-1)[:2]), workers=workers
    )
    if not (OUT / f"{stage}.json").exists():
        write(OUT / f"{stage}.json", result)
    print(result)


def sources(workers):
    """Populate missing conventional training files without rewriting any V2 result."""
    from liteworld.v2.data import generate_one, manifest, resolution

    assert resolution() == 80
    files = [Path(p) for p in manifest("full")["train"]]
    missing = [p for p in files if not p.exists()]
    if missing:
        files[0].parent.mkdir(exist_ok=True, parents=True)
        torch.set_num_threads(1)
        with mp.get_context("fork").Pool(workers) as pool:
            for i, _ in enumerate(pool.imap_unordered(generate_one, missing), 1):
                if i % 100 == 0:
                    print(i, len(missing), flush=True)


def audit_splits():
    """Check the disjoint sources and archived sensor/action alignments."""
    import hashlib

    from liteworld.v2.diagnostics import table

    rows = []
    seen = set()
    for k, offset, size in [("train", 710000, 625), ("val", 720000, 64), ("test", 730000, 80)]:
        files = sorted((ROOT / k).glob("*.npz"))
        assert len(files) == size
        for i, path in enumerate(files):
            with np.load(path) as d:
                task = json.loads(str(d["task"]))
                assert str(task["seed"]) == path.stem == str(offset + i)
                key = tuple(task["physics"])
                assert key not in seen
                seen.add(key)
                h, imgs, t = d["h"], d["d"], d["t"]
                assert h.shape == (len(imgs) + 1, 48) and imgs.shape[1:] == (80, 80)
                np.testing.assert_array_equal(h[t, 33:45], d["last"])
                assert d["integration"].shape[0] == len(d["memory"]) == len(t) == 8
                assert d["memory"].shape[0] == 8 and np.isfinite(d["memory"]).all()
                y = d["y"]
                np.testing.assert_array_equal(
                    y[..., 14], 1 - (np.cumsum(y[..., 10], axis=2) - y[..., 10])
                )
                rows.append(
                    dict(
                        split=k,
                        seed=task["seed"],
                        kind=task["kind"],
                        ticks=len(imgs),
                        branch_ticks=int(y[..., 14].sum()),
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
                )
    table(OUT / "manifest.csv", rows)
