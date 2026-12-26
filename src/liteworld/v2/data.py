"""Independent, resumable episodes with causal multimodal observations."""

import json
import multiprocessing as mp
import resource
from pathlib import Path
from time import perf_counter as now

import numpy as np
import torch

from liteworld.data.episodes import history_row
from liteworld.v2.course import END, CourseSim, course

CFG = json.loads(Path("configs/v2.json").read_text())
OUT = Path("results/v2")
RUN = Path("runs/v2")
DATA = Path("datasets/v2")
BASE = {"train": 200000, "val": 300000, "test": 400000}
SIM = None


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def profile_sensor():
    torch.set_num_threads(1)
    sim = CourseSim()
    sim.begin(course(177777, "mixed"))
    records = []
    for n in CFG["resolutions"]:
        dt = []
        images = []
        for _ in range(60):
            start = now()
            images.append(sim.depth(n))
            dt.append(1000 * (now() - start))
        records.append(
            dict(
                res=n,
                ms=np.median(dt),
                p95=np.percentile(dt, 95),
                bins=len(np.unique(images[0])),
                bytes=n * n,
            )
        )
    t = now()
    for _ in range(60):
        sim.advance(_, np.array([0.75, 0.3, 0]))
    step = (now() - t) * 1000 / 60
    # Finest setting that resolves the obstacle and stays within 30% of simulation cost.
    valid = [r for r in records if r["bins"] >= 50 and r["ms"] < 0.30 * step]
    res = max(valid or [min(records, key=lambda x: x["ms"])], key=lambda x: x["res"])["res"]
    stats = dict(selected=res, depth=records, physics_ms=step, physics_steps_s=50000 / step)
    print(stats, flush=True)
    write(OUT / "camera.json", stats)


def resolution():
    return json.loads((OUT / "camera.json").read_text())["selected"]


def generate_one(path):
    global SIM
    if path.exists():
        with np.load(path) as d:
            return len(d["u"])
    if SIM is None:
        SIM = CourseSim()
    sim = SIM
    seed = int(path.stem)
    c = course(seed)
    r = np.random.default_rng(seed + 900000)
    s = sim.begin(c)
    h = [history_row(s, sim.d.qpos, sim.d.qvel, sim.action, np.zeros(3))]
    res = resolution()
    depth = [sim.depth(res)]
    poses = [sim.d.qpos.copy()]
    u = np.array([c.speed, 0, 0])
    rows = []
    steer = r.choice([-1.0, 0.0, 1.0]) * r.uniform(0.18, 0.56)
    for i in range(END):
        if i % 9 == 0:
            target = np.array(
                [r.uniform(0.48, 1.36), r.uniform(-0.42, 0.42), r.uniform(-0.65, 0.65)]
            )
            if i < 27 and c.kind in ("barrier", "mixed"):
                target[1:] = [steer, r.uniform(-0.18, 0.18)]
            if i >= 27 and r.random() < 0.45:
                target[1:] = [np.clip(-0.5 * sim.d.qpos[1], -0.46, 0.46), 0]
        u = np.clip(
            0.55 * u + 0.45 * target + r.normal(0, [0.08, 0.065, 0.115]),
            [0.18, -0.66, -1.12],
            [1.52, 0.66, 1.12],
        )
        s, a, tau, event = sim.advance(i, u)
        rows.append((u, target, a, tau, event))
        h.append(history_row(s, sim.d.qpos, sim.d.qvel, a[-1], u))
        depth.append(sim.depth(res))
        poses.append(sim.d.qpos.copy())
        if event[1]:
            break
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            task=json.dumps(c.record()),
            h=h,
            depth=depth,
            poses=poses,
            t=np.arange(len(h)) * 0.1,
            terminal=np.arange(len(rows)) == len(rows) - 1,
            **dict(zip(["u", "ref", "action", "torque", "event"], map(np.asarray, zip(*rows)))),
        )
    tmp.replace(path)
    return len(rows)


def audit(files):
    n = 0
    stats = {}
    seen = set()
    unique = set()
    for split, paths in files.items():
        totals = np.zeros(3, int)
        lengths = []
        kinds = {}
        for path in paths:
            with np.load(path) as d:
                task = json.loads(str(d["task"]))
                seed = task["seed"]
                assert seed not in seen and BASE[split] <= seed < BASE[split] + 100000
                assert tuple(task["physics"]) not in unique
                unique.add(tuple(task["physics"]))
                seen.add(seed)
                kinds[task["kind"]] = kinds.get(task["kind"], 0) + 1
                h, u, image, event = d["h"], d["u"], d["depth"], d["event"]
                k = len(u)
                assert h.shape == (k + 1, 48) and np.isfinite(h).all()
                assert (
                    image.shape == (k + 1, resolution(), resolution()) and image.dtype == np.uint8
                )
                assert np.ptp(image) > 50 and np.allclose(h[1:, -3:], u)
                assert np.array_equal(d["terminal"], np.arange(k) == k - 1)
                assert not event[:-1, 1].any() and (event[-1, 1] or k == END)
                assert np.allclose(h[1:, 33:45], d["action"][:, -1])
                assert np.allclose(d["t"], np.arange(k + 1) * 0.1)
                assert np.all(abs(d["torque"]) <= np.tile([23.7, 23.7, 35.55], 4) + 1e-4)
                totals += event.any(0)
                lengths.append(k)
                n += Path(path).stat().st_size
        stats[split] = dict(
            steps=sum(lengths),
            episodes=len(lengths),
            kinds=kinds,
            unstable_fall_collision=totals.tolist(),
        )
    return dict(splits=stats, bytes=n)


def manifest(stage):
    return json.loads((OUT / f"{stage}_manifest.json").read_text())


def generate(stage):
    torch.set_num_threads(1)
    pilot = stage == "pilot"
    targets = (
        {"train": CFG["pilot_steps"], "val": 1500}
        if pilot
        else {k: CFG[k + "_steps"] for k in BASE}
    )
    files = {}
    start = now()
    progress = []
    with mp.get_context("fork").Pool(CFG["workers"]) as pool:
        for split, target in targets.items():
            directory = DATA / split
            directory.mkdir(exist_ok=True, parents=True)
            paths = files[split] = []
            n = 0
            while n < target:
                count = min(100, (target - n + END - 1) // END)
                batch = [directory / f"{BASE[split] + len(paths) + j}.npz" for j in range(count)]
                n += sum(pool.map(generate_one, batch, chunksize=1))
                paths.extend(map(str, batch))
                progress.append([split, n, now() - start])
                print(split, n, round(now() - start, 1), flush=True)
    stats = audit(files)
    stats.update(
        wall_s=now() - start,
        cpu_s=sum(resource.getrusage(-1)[:2]),
        peak_worker_mib=resource.getrusage(-1).ru_maxrss / 1024,
        progress=progress,
    )
    print(stats["splits"], flush=True)
    write(OUT / f"{stage}_manifest.json", files)
    write(OUT / f"{stage}_audit.json", stats)


def subset():
    paths = []
    n = 0
    while n < 25000:
        path = DATA / "train" / f"{BASE['train'] + len(paths)}.npz"
        with np.load(path) as d:
            n += len(d["u"])
        paths.append(str(path))
    files = {"train": paths, "val": manifest("pilot")["val"]}
    write(OUT / "subset_audit.json", audit(files))
    write(OUT / "subset_manifest.json", files)
