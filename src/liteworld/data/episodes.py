"""One compressed file per episode. No simulator parameters in the feature path."""

import json
import multiprocessing as mp
import resource
import time
from pathlib import Path

import numpy as np

from liteworld.controllers.base import LIMIT
from liteworld.env.go2 import DT, Go2

ROOT = Path("datasets")
SEEDS = dict(train=10000, val=30000, test=50000)
SIZES = dict(pilot=dict(train=5000, val=1000), full=dict(train=25000, val=3000, test=3000))
SIM = None


def history_row(state, q, v, action, command):
    return np.concatenate([state, q[-12:], v[-12:], action, command]).astype(np.float32)


def physics(rng, slope):
    return (
        rng.uniform(0.24, 1.2),
        rng.uniform(0, 3.2),
        rng.uniform(0.8, 1.3),
        rng.uniform(0.68, 1.0),
        slope,
    )


def generate_one(item):
    global SIM
    split, seed = item
    path = ROOT / split / f"{seed}.npz"
    if path.exists():
        with np.load(path) as d:
            return len(d["u"])
    if SIM is None:
        SIM = Go2()
    sim = SIM
    rng = np.random.default_rng(seed)
    slope = rng.uniform(-0.10, 0.10)
    p, after = physics(rng, slope), physics(rng, slope)
    change, push = rng.integers(27, 56), rng.integers(60, 85)
    impulse = rng.uniform(20, 105) * rng.choice([-1, 1])
    s = sim.reset(p)
    states, poses, rates = [s], [sim.d.qpos.copy()], [sim.d.qvel.copy()]
    records = []
    u = np.zeros(3)
    next_switch = 0
    for t in range(100):
        if t == change:
            p = after
            sim.set_physics(p)
        if t == next_switch:
            ref = rng.uniform([0.12, -0.48, -1.1], [1.38, 0.48, 1.1])
            next_switch += rng.integers(5, 20)
        u = np.clip(0.37 * u + 0.63 * ref + rng.normal(0, [0.115, 0.09, 0.18]), -LIMIT, LIMIT)
        force = impulse if t == push else 0.0
        s, a, tau = sim.step(u, force)
        states.append(s)
        poses.append(sim.d.qpos.copy())
        rates.append(sim.d.qvel.copy())
        records.append((u, ref, a, tau, p, force, t == change, sim.fallen()))
        if sim.fallen():
            break
    arrays = dict(
        zip(
            ("u", "ref", "action", "torque", "physical", "force", "switch", "fall"),
            map(np.asarray, zip(*records)),
        )
    )
    n = len(records)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            seed=seed,
            s=states,
            q=poses,
            v=rates,
            t=np.arange(n + 1) * DT,
            terminal=np.arange(n) == n - 1,
            **arrays,
        )
    tmp.replace(path)
    return n


def audit(manifest):
    seeds, configs = set(), set()
    counts = {}
    for split, files in manifest.items():
        count = falls = switches = pushes = 0
        for path in files:
            with np.load(path) as d:
                seed = int(d["seed"])
                assert seed == int(Path(path).stem) and seed not in seeds
                assert SEEDS[split] <= seed < SEEDS[split] + 20000
                seeds.add(seed)
                a = {k: d[k] for k in d.files}
            n = len(a["u"])
            assert a["s"].shape == (n + 1, 9) and a["action"].shape == (n, 5, 12)
            assert a["torque"].shape == (n, 50, 12)
            assert (abs(a["torque"]) <= np.tile([23.7, 23.7, 35.55], 4) + 1e-5).all()
            assert all(np.isfinite(v).all() for v in a.values())
            assert (abs(a["u"]) <= LIMIT).all() and np.allclose(a["t"], np.arange(n + 1) * DT)
            assert np.array_equal(a["terminal"], np.arange(n) == n - 1)
            assert not a["fall"][:-1].any() and (n == 100 or a["fall"][-1])
            for cfg in np.unique(a["physical"], axis=0):
                assert tuple(cfg) not in configs
                configs.add(tuple(cfg))
            count += n
            falls += int(a["fall"].sum())
            switches += int(a["switch"].sum())
            pushes += int(np.count_nonzero(a["force"]))
        counts[split] = dict(
            episodes=len(files), steps=count, falls=falls, switches=switches, pushes=pushes
        )
    return counts


def generate(stage, workers=3):
    if not Path("results/benchmark.json").exists():
        raise RuntimeError("Run benchmark before generation")
    start = time.monotonic()
    manifest = {}
    with mp.get_context("fork").Pool(workers) as pool:
        for split, target in SIZES[stage].items():
            (ROOT / split).mkdir(parents=True, exist_ok=True)
            paths = manifest[split] = []
            n = 0
            while n < target:
                seeds = range(
                    SEEDS[split] + len(paths), SEEDS[split] + len(paths) + (target - n + 99) // 100
                )
                n += sum(pool.map(generate_one, [(split, s) for s in seeds], chunksize=1))
                paths.extend(str(ROOT / split / f"{s}.npz") for s in seeds)
                print(split, n, flush=True)
    stats = audit(manifest)
    stats.update(
        wall_s=time.monotonic() - start,
        workers=workers,
        peak_worker_mib=resource.getrusage(-1).ru_maxrss / 1024,
        cpu_s=sum(getattr(resource.getrusage(-1), k) for k in ("ru_utime", "ru_stime")),
        bytes=sum(Path(p).stat().st_size for files in manifest.values() for p in files),
    )
    print(stats)
    for name, content in [("manifest", manifest), ("audit", stats)]:
        Path(f"results/{stage}_{name}.json").write_text(json.dumps(content, indent=2))
