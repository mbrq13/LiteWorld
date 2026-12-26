import hashlib
import json
import multiprocessing as mp
import resource
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from liteworld.data.episodes import history_row
from liteworld.env.go2 import Go2
from liteworld.evaluation.metrics import metrics
from liteworld.evaluation.scenarios import CHANGE, PUSH, scenario
from liteworld.models.world import restore
from liteworld.planning.cem import CEM, feedback

METHODS = dict(
    B0=[], B1=[], B2=["plain"], B3=["ctx0"], B4=["ctx0", "ctx1", "ctx2"], Single=["single"]
)
SIM = None
MODELS = {}


def run(sim, models, cfg, method, case, seed, capture=None):
    refs, start, after, force = scenario(case, seed)
    state = sim.reset(start)
    planner = CEM(models, cfg, seed) if models else None
    filtered = np.zeros(3)
    history = deque(maxlen=cfg["history"])
    states, commands, times, xyz = [], [], [], [sim.d.qpos[:3].copy()]
    for t, ref in enumerate(refs):
        if t == CHANGE:
            sim.set_physics(after)
        tick = time.perf_counter()
        if planner and len(history) == history.maxlen:
            u = planner.plan(state, np.stack(history), ref)
            times.append(1000 * (time.perf_counter() - tick))
        elif method == "B1":
            u = feedback(state, ref, filtered)
        else:
            u = ref
        state, a, _ = sim.step(u, force if t == PUSH else 0.0, capture)
        history.append(history_row(state, sim.d.qpos, sim.d.qvel, a[-1], u))
        states.append(state)
        commands.append(u)
        xyz.append(sim.d.qpos[:3].copy())
        if sim.fallen():
            break
    row = metrics(refs, states, np.array(xyz), sim.fallen(), force != 0.0)
    key = hashlib.sha256(
        np.concatenate([refs.ravel(), start, after, [force]]).tobytes()
    ).hexdigest()
    return dict(
        **row,
        method=method,
        scenario=case,
        seed=seed,
        task=key,
        steps=len(states),
        plan_ms=times,
        commands=np.array(commands).tolist(),
        states=np.array(states).tolist(),
        xyz=np.array(xyz).tolist(),
        start=start,
        after=after,
        force=force,
        reference=refs.tolist(),
    )


def worker(job):
    global SIM
    stage, cfg, method, case, seed, path = job
    if SIM is None:
        SIM = Go2()
    for name in METHODS[method]:
        if name not in MODELS:
            MODELS[name] = restore(f"runs/{stage}/{name}.pt")
    tick, cpu = time.monotonic(), time.process_time()
    row = run(SIM, [MODELS[n] for n in METHODS[method]], cfg, method, case, seed)
    row.update(
        wall_s=time.monotonic() - tick,
        cpu_s=time.process_time() - cpu,
        rss_mib=resource.getrusage(0).ru_maxrss / 1024,
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, allow_nan=False))
    tmp.replace(path)
    return method, case, seed


def evaluate(stage, cfg, label, methods, cases, seeds):
    torch.set_num_threads(1)
    folder = Path("runs") / label / "episodes"
    folder.mkdir(exist_ok=True, parents=True)
    spec = dict(
        stage=stage,
        cfg=cfg,
        methods=methods,
        cases=cases,
        seeds=list(seeds),
        weights={
            n: hashlib.sha256(Path(f"runs/{stage}/{n}.pt").read_bytes()).hexdigest()
            for method in methods
            for n in METHODS[method]
        },
    )
    config = Path(f"results/{label}_protocol.json")
    if any(folder.glob("*.json")) and (
        not config.exists() or json.loads(config.read_text()) != spec
    ):
        raise ValueError("Choose a new label for changed evaluation settings")
    config.write_text(json.dumps(spec, indent=2))
    jobs = []
    paths = []
    for case in cases:
        for seed in seeds:
            for method in methods:
                path = folder / f"{case}_{seed}_{method}.json"
                paths.append(path)
                if not path.exists():
                    jobs.append((stage, cfg, method, case, seed, path))
    t = time.monotonic()
    if jobs:
        with mp.get_context("fork").Pool(cfg["workers"]) as pool:
            for i, key in enumerate(pool.imap_unordered(worker, jobs), 1):
                if i % 20 == 0:
                    print(i, len(jobs), key, round(time.monotonic() - t, 2), flush=True)
    rows = [json.loads(p.read_text()) for p in paths]
    for case in cases:
        for method in methods:
            sub = [r for r in rows if r["scenario"] == case and r["method"] == method]
            latency = sum((r["plan_ms"] for r in sub), [])
            print(
                case,
                method,
                *[round(np.mean([r[k] for r in sub]), 4) for k in ["score", "fall", "forward_m"]],
                np.percentile(latency or [0], 95),
            )
    if len(jobs) == len(paths):
        Path(f"results/{label}_time.json").write_text(
            json.dumps(
                dict(
                    wall_s=time.monotonic() - t,
                    cpu_s=sum(r["cpu_s"] for r in rows),
                    peak_worker_mib=max(r["rss_mib"] for r in rows),
                )
            )
        )
    return rows
