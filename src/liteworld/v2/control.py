"""Matched straight-course evaluation. Targets and event schedules are exogenous."""

import hashlib
import json
import multiprocessing as mp
import resource
from collections import deque
from pathlib import Path
from time import perf_counter as now

import numpy as np
import torch

from liteworld.data.episodes import history_row
from liteworld.models.world import restore
from liteworld.planning.cem import CEM
from liteworld.v2.course import END, GOAL, CourseSim, course
from liteworld.v2.data import CFG, OUT, RUN, resolution, write
from liteworld.v2.diagnostics import EVENTS, table
from liteworld.v2.planner import Planner, Tracker, guide
from liteworld.v2.train import load

CASES = ["id", "barrier", "ramp", "rough", "traction", "mixed"]
METHODS = ["B0", "B3", "B4", "Depth", "V2-P", "V2-V", "V2-R", "RiskOnly", "Guard"]
SIM = None
NETS = {}


def factory(method, seed, weight, tail):
    if method in ("B0", "Depth"):
        return None
    if method in ("B3", "B4"):
        cfg = json.loads(Path("results/final_protocol.json").read_text())["cfg"]
        for i in range(1 if method == "B3" else 3):
            if i not in NETS:
                NETS[i] = restore(f"runs/full/ctx{i}.pt")
        return CEM([NETS[i] for i in range(1 if method == "B3" else 3)], cfg, seed)
    key = "P" if method in ("V2-P", "Guard") else "V"
    if key not in NETS:
        NETS[key] = load(key)
    cal = json.loads((OUT / "calibration.json").read_text())[key]
    return Planner(NETS[key], np.array([cal[e][:2] for e in EVENTS]).T, method, seed, weight, tail)


def trial(method, kind, seed, weight=1.0, tail=0.25, vertical=True, capture=None):
    global SIM
    if SIM is None:
        SIM = CourseSim()
    sim = SIM
    task = course(seed, kind)
    state = sim.begin(task)
    planner = factory(method, seed, weight, tail)
    ctx = planner.net.spec["length"] if isinstance(planner, Planner) else 10
    first = history_row(state, sim.d.qpos, sim.d.qvel, sim.action, np.zeros(3))
    history = deque([first] * ctx, maxlen=ctx)
    depth = deque(maxlen=ctx)
    obs = Tracker(vertical)
    ref = np.array([task.speed, 0.0, 0.0])
    poses = [sim.d.qpos[:3].copy()]
    times = []
    render = []
    records = []
    n = resolution()
    for t in range(END):
        start = now()
        img = sim.depth(n)
        render.append((now() - start) * 1000)
        tick = now()
        if not depth:
            depth.extend([img] * ctx)
        else:
            depth.append(img)
        pose = np.array([*sim.d.qpos[:2], np.arctan2(sim.rot[1, 0], sim.rot[0, 0])])
        risk = np.zeros(3)
        plan = np.zeros((CFG["horizon"], 2))
        obstacle = obs.update(img, state) if method in ("Depth", "V2-V", "V2-R", "Guard") else None
        if method == "Depth":
            u = guide(ref, pose, obstacle)
        elif isinstance(planner, Planner):
            u, risk, plan = planner.plan(np.stack(history), np.stack(depth), ref, pose, obstacle)
        elif isinstance(planner, CEM) and t >= 10:
            u = planner.plan(state, np.stack(history), ref)
        else:
            u = ref
        if t >= 10 or not isinstance(planner, CEM):
            times.append(1000 * (now() - tick))
        q = []
        state, a, _, events = sim.advance(t, u, q.append if capture is not None else None)
        if capture is not None:
            capture.append((q, img, risk, plan, pose, u, state))
        history.append(history_row(state, sim.d.qpos, sim.d.qvel, a[-1], u))
        poses.append(sim.d.qpos[:3].copy())
        records.append((state, events, u, risk))
        if events[1]:
            break
    state, events, cmd, risk = map(np.array, zip(*records))
    return dict(
        task=task.record(),
        method=method,
        kind=kind,
        seed=seed,
        poses=np.array(poses).tolist(),
        events=events.tolist(),
        state=state.tolist(),
        u=cmd.tolist(),
        risk=risk.tolist(),
        latency=times,
        camera=render,
    )


def metric(row):
    s, e, p = map(np.asarray, [row["state"], row["events"], row["poses"]])
    n = len(s)
    task = row["task"]
    vel = np.zeros((END, 3))
    vel[:n] = s[:, :3]
    err = (vel - [task["speed"], 0, 0]) ** 2
    take = np.where((p[:, 0] >= GOAL) & (abs(p[:, 1]) <= 0.75))[0]
    fall, hit = e[:, 1:].any(0)
    success = bool(len(take)) and not (fall or hit)
    goal_time = float(take[0] * 0.1) if success else None
    ok = err @ [1.0, 1.0, 0.4] < 0.24**2
    ok[:n] &= ~e[:, 0]
    adapt = None
    for i in range(task["change"], min(task["impact"], n) - 2):
        if ok[i : i + 3].all():
            adapt = 0.1 * (i + 1 - task["change"])
            break
    tilt = np.sqrt(((s[:, 3:5] ** 2).sum() + END - n) / END)
    vx, vy, yaw = np.sqrt(err.mean(0))
    return dict(
        kind=row["kind"],
        method=row["method"],
        seed=row["seed"],
        pair=hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest(),
        success=int(success),
        fall=int(fall),
        collision=int(hit),
        x_m=p[-1, 0] - p[0, 0],
        effective_m=float(np.clip(p[-1, 0] - p[0, 0], 0, GOAL)) * (not (fall or hit)),
        goal_time=goal_time,
        time_capped=goal_time or END * 0.1,
        vx=vx,
        vy=vy,
        yaw=yaw,
        tracking=np.sqrt(np.mean(err @ [1.0, 1.0, 0.4])),
        unstable=(int(e[:, 0].sum()) + END - n) / END,
        tilt=tilt,
        adapted=int(adapt is not None),
        adapt_s=adapt or (task["impact"] - task["change"]) * 0.1,
        steps=n,
        intervention=np.sqrt(np.mean((np.asarray(row["u"]) - [task["speed"], 0, 0]) ** 2)),
    )


def worker(job):
    path, args = job
    row = trial(*args)
    write(path, row)
    return metric(row)


def evaluate(label, methods, cases, seeds, weight=1.0, tail=0.25):
    torch.set_num_threads(1)
    folder = RUN / label
    folder.mkdir(exist_ok=True, parents=True)
    config = dict(
        methods=methods,
        cases=cases,
        seeds=list(seeds),
        weight=weight,
        tail=tail,
        cfg=CFG,
        resolution=resolution(),
    )
    if any(m.startswith("V2") or m == "RiskOnly" for m in methods):
        config["hashes"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (RUN / "V.pt", RUN / "P.pt", OUT / "calibration.json")
        }
    path = OUT / f"{label}_protocol.json"
    if any(folder.glob("*.json")) and json.loads(path.read_text()) != config:
        raise ValueError("Study already exists with a different protocol")
    write(path, config)
    paths = []
    jobs = []
    for kind in cases:
        for seed in seeds:
            for method in methods:
                p = folder / f"{kind}_{seed}_{method}.json"
                paths.append(p)
                if not p.exists():
                    jobs.append((p, (method, kind, seed, weight, tail, label != "difficulty")))
    start = now()
    if jobs:
        with mp.get_context("fork").Pool(CFG["workers"]) as pool:
            for i, _ in enumerate(pool.imap_unordered(worker, jobs), 1):
                if i % 30 == 0:
                    print(i, len(jobs), round(now() - start, 1), flush=True)
    if len(jobs) == len(paths):
        write(
            OUT / f"{label}_time.json",
            dict(
                wall_s=now() - start,
                cpu_s=sum(resource.getrusage(-1)[:2]),
                peak_worker_mib=resource.getrusage(-1).ru_maxrss / 1024,
            ),
        )
    records = [json.loads(p.read_text()) for p in paths]
    rows = [metric(x) for x in records]
    table(OUT / f"{label}_episodes.csv", rows)
    if label == "final":
        from liteworld.v2.diagnostics import policy_risk

        policy_risk(records)
    results = []
    pooled = []
    for kind in [*cases, "pooled"]:
        for m in methods:
            group = [
                r for r in rows if (kind == "pooled" or r["kind"] == kind) and r["method"] == m
            ]
            raw = [
                r for r in records if (kind == "pooled" or r["kind"] == kind) and r["method"] == m
            ]
            times = np.concatenate([r["latency"] for r in raw])
            render = np.concatenate([r["camera"] for r in raw])
            z = dict(
                kind=kind,
                method=m,
                n=len(group),
                p50_ms=np.median(times),
                p95_ms=np.percentile(times, 95),
                camera_p95_ms=np.percentile(render, 95),
                late=int((times > 100).sum()),
            )
            for k in list(group[0])[4:]:
                vals = [r[k] for r in group if r[k] is not None]
                z[k] = np.mean(vals) if vals else None
                z[k + "_sd"] = np.std(vals, ddof=1) if len(vals) > 1 else None
            print(
                kind,
                m,
                *[
                    round(z[k], 3)
                    for k in ["success", "fall", "collision", "x_m", "tracking", "p95_ms"]
                ],
            )
            (pooled if kind == "pooled" else results).append(z)
    table(OUT / f"{label}_pooled.csv", pooled)
    table(OUT / f"{label}_summary.csv", results)
    if "V2-R" in methods and len(methods) > 1:
        paired = []
        for case in cases + ["pooled"]:
            for m in methods:
                if m == "V2-R":
                    continue
                for k in [
                    "success",
                    "fall",
                    "collision",
                    "effective_m",
                    "x_m",
                    "time_capped",
                    "tracking",
                    "unstable",
                    "adapt_s",
                ]:

                    def matrix(name):
                        data = sorted(
                            [
                                r
                                for r in rows
                                if r["method"] == name and (r["kind"] == case or case == "pooled")
                            ],
                            key=lambda r: (r["kind"], r["seed"]),
                        )
                        return np.array([r[k] for r in data]).reshape(-1, len(seeds)), [
                            r["pair"] for r in data
                        ]

                    a, ka = matrix("V2-R")
                    b, kb = matrix(m)
                    assert ka == kb
                    diff = (a - b).mean(0)
                    boot = np.random.default_rng(711).choice(diff, (10000, len(seeds))).mean(1)
                    paired.append(
                        dict(
                            kind=case,
                            contrast="V2-R minus " + m,
                            metric=k,
                            seeds=len(seeds),
                            mean=diff.mean(),
                            lo=np.percentile(boot, 2.5),
                            hi=np.percentile(boot, 97.5),
                        )
                    )
        table(OUT / f"{label}_paired.csv", paired)


def tune():
    import csv

    configs = [(1.0, 0.25), (1.0, 0.0), (0.45, 0.25), (2.0, 0.25)]
    trials = []
    for i, (weight, tail) in enumerate(configs):
        name = f"sweep{i}"
        evaluate(name, ["V2-R"], ["traction", "mixed"], range(530000, 530012), weight, tail)
        rows = list(csv.DictReader((OUT / f"{name}_episodes.csv").open()))

        def avg(k):
            return float(np.mean([float(r[k]) for r in rows]))

        utility = (
            avg("success")
            - 0.5 * avg("fall")
            - 0.25 * avg("collision")
            + 0.12 * avg("effective_m") / GOAL
            - 0.1 * avg("tracking")
        )
        trials.append(
            dict(
                weight=weight,
                tail=tail,
                utility=utility,
                success=avg("success"),
                fall=avg("fall"),
                collision=avg("collision"),
                effective_m=avg("effective_m"),
            )
        )
        print(trials[-1], flush=True)
    write(
        OUT / "tuning.json",
        dict(candidates=trials, selected=max(trials, key=lambda x: x["utility"])),
    )


def final():
    choice = json.loads((OUT / "tuning.json").read_text())["selected"]
    evaluate(
        "final",
        METHODS,
        CASES,
        range(600000, 600000 + CFG["episodes"]),
        choice["weight"],
        choice["tail"],
    )
