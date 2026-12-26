"""One common Guard prefix. Only selected candidate plans are physically queried."""

import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch

from liteworld.cf.control import forecast
from liteworld.cf.data import RAD, course, history_row, restore, snap
from liteworld.cf.model import inputs
from liteworld.cf.train import SEEDS
from liteworld.recovery.oracle import OUT, system
from liteworld.v2.control import Tracker, factory, table

ARMS = ("uniform", "focus", "active")
SIZES = {920000: 192, 930000: 48, 940000: 80}
ROOT = Path("datasets/recovery")
KINDS = ("mixed", "support", "traction")


def scenario(seed, kind=None):
    c = course(seed, kind or KINDS[(seed % 10000) % 3])
    if seed >= 950000:
        c.change, c.impact = 13, 38
        c.push *= 1.08
    return c


def branch(sim, t, packed, u):
    restore(sim, t, packed)
    start = sim.d.qpos[:2].copy()
    y = np.zeros((6, 15), "f")
    live = True
    for i, a in enumerate(u):
        s, _, _, e = sim.advance(t + i, a)
        if live:
            y[i] = np.r_[s, e, sim.d.qpos[:2] - start, 1]
        live = live and not e[1]
    return y


@torch.inference_mode()
def utility(x, plans):
    # Frozen committee, evaluated before any acquisition rollouts.
    n, k = plans.shape[:2]
    xx = torch.tensor(x, dtype=torch.float32).repeat_interleave(k, 0)
    u = torch.tensor(plans, dtype=torch.float32).flatten(0, 1)
    predictions = [forecast("direct", f, xx, u) for f in SEEDS]
    p = np.stack([(v[:, 1] + 0.7 * v[:, 2]).numpy().reshape(n, k) for v, _, _ in predictions])
    progress = np.mean([s[:, -1, 9].numpy().reshape(n, k) for _, s, _ in predictions], 0)
    risk = p.mean(0)
    unc = p.std(0)
    value = 0.2 * np.clip(progress, 0, 1) - risk
    weight = 0.01 + np.ptp(risk, axis=1) + unc.max(1) + np.maximum(value.max(1) - value[:, 0], 0)
    return weight, np.stack((value, risk, unc), 1)


def select(seed, arm, events, weights, scores):
    n = len(events)
    rng = np.random.default_rng([seed, 1])
    w = np.ones(n)
    if arm == "focus":
        w = np.array([0.05 + events[t : t + 6].any() for t in range(n)])
    if arm == "active":
        w = weights
    idx = rng.choice(n, 5, replace=False, p=w / w.sum())
    choices = []
    for t in idx:
        rng = np.random.default_rng([seed, 2, t])
        opts = [0]
        if arm == "active":
            for criterion in scores[t]:
                opts.append(next(int(i) for i in np.argsort(-criterion) if i not in opts))
        else:
            opts.extend(rng.choice(np.arange(1, scores.shape[-1]), 3, replace=False))
        choices.append(opts)
    return idx, np.array(choices)


def collect(seed):
    path = ROOT / f"{seed}.npz"
    if path.exists():
        return
    sim = system()
    c = scenario(seed)
    s = sim.begin(c)
    ref = np.array([c.speed, 0.0, 0.0])
    planner = factory("Guard", seed, 0.45, 0.25)
    tr = Tracker()
    captured = []

    # Intercept proposals without editing the cached Guard predictor.
    class Capture:
        spec = planner.net.spec
        encode = planner.net.encode
        risk = planner.net.risk
        original = planner.net

        def rollout(self, s, z, u):
            captured.append(u[:, :6].clone())
            return self.original.rollout(s, z, u)

    planner.net = Capture()
    states, images, hist, plans, events = [], [], [], [], []
    u = np.zeros(3)
    for t in range(60):
        states.append(snap(sim))
        img = sim.depth(80)
        images.append(img)
        hist.append(history_row(s, sim.d.qpos, sim.d.qvel, sim.action, u))
        pose = np.r_[sim.d.qpos[:2], np.arctan2(sim.rot[1, 0], sim.rot[0, 0])]
        idx = np.maximum(0, np.arange(t - 9, t + 1))
        captured.clear()
        u, _, _ = planner.plan(
            np.stack([hist[i] for i in idx]),
            np.stack([images[i] for i in idx]),
            ref,
            pose,
            tr.update(img, s),
        )
        plans.append(torch.cat([captured[-1], captured[-2]]).numpy())
        s, _, _, e = sim.advance(t, u)
        events.append(e)
        if e[1:].any():
            break
    plans = np.stack(plans)
    assert (abs(plans - ref) <= RAD + 1e-6).all()
    events = np.stack(events)
    x = inputs(np.stack(hist), np.stack(images), np.arange(len(states))).astype("f")
    weights, scores = utility(x, plans)
    rec = dict(
        task=json.dumps(c.record()),
        x=x,
        events=events,
        weights=weights,
        proposals=plans,
        scores=scores,
        **dict(zip(("integration", "memory", "last"), map(np.stack, zip(*states)))),
    )
    for arm in ARMS if seed < 930000 else ARMS[:1]:
        t, i = select(seed, arm, events, weights, scores)
        u = plans[t[:, None], i]
        y = np.array([[branch(sim, j, states[j], a) for a in bank] for j, bank in zip(t, u)])
        rec[arm + "_t"] = t
        rec[arm + "_i"] = i
        rec[arm + "_y"] = y
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **rec)
    tmp.replace(path)


def load(base, arm="uniform", n=None):
    xx, uu, yy = [], [], []
    for seed in range(base, base + (n or SIZES[base])):
        with np.load(ROOT / f"{seed}.npz") as f:
            t = f[arm + "_t"]
            xx.append(f["x"][t])
            uu.append(f["proposals"][t[:, None], f[arm + "_i"]])
            yy.append(f[arm + "_y"])
    return tuple(torch.from_numpy(np.concatenate(v)) for v in (xx, uu, yy))


def audit():
    import hashlib

    rows = []
    physics = set()
    for base, n in SIZES.items():
        for k in range(base, base + n):
            path = ROOT / f"{k}.npz"
            with np.load(path) as f:
                c = json.loads(str(f["task"]))
                p = tuple(c["physics"])
                assert c["seed"] == k and p not in physics
                physics.add(p)
                for arm in ARMS if base == 920000 else ARMS[:1]:
                    t = f[arm + "_t"]
                    assert len(set(t)) == 5 and max(t) < len(f["events"])
                    y = f[arm + "_y"]
                    assert y.shape == (5, 4, 6, 15) and np.isfinite(y).all()
                    assert (y[..., 14] == (1 - y[..., 10].cumsum(2) + y[..., 10])).all()
                    fail = y[..., 10:12].any((2, 3))
                    rows.append(
                        dict(
                            seed=k,
                            arm=arm,
                            kind=c["kind"],
                            prefix=len(f["events"]) + 4,
                            steps=50 * (len(f["events"]) + 4 + 120),
                            valid=int(y[..., 14].sum()),
                            bad=int(fail.sum()),
                            mixed=int((fail.any(1) & ~fail.all(1)).sum()),
                            saved=int((fail[:, 0] & ~fail.all(1)).sum()),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        )
                    )
    table(OUT / "manifest.csv", rows)


def main():
    assert json.loads((OUT / "gate.json").read_text())["go"]
    ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    start = time.monotonic()
    with mp.get_context("fork").Pool(4) as pool:
        ids = [b + i for b, n in SIZES.items() for i in range(n)]
        for i, _ in enumerate(pool.imap_unordered(collect, ids), 1):
            if i % 10 == 0:
                print(i, time.monotonic() - start, flush=True)
    audit()


if __name__ == "__main__":
    main()
