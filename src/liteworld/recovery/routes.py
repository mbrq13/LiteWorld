"""Privileged selection of complete feedback trajectories for diagnosis only."""

import json
import multiprocessing as mp
import time

import numpy as np
import torch

from liteworld.cf.trials import Tracker, constrain, guide, metric
from liteworld.recovery.acquire import scenario, system
from liteworld.recovery.control import KINDS, SEEDS_TEST
from liteworld.recovery.oracle import OUT, RUN, table, write


def routes(job):
    seed, kind = job
    path = RUN / "routes" / f"{seed}_{kind}.json"
    if path.exists():
        return json.loads(path.read_text())
    c = scenario(seed, kind)
    sim = system()
    ref = np.array([c.speed, 0.0, 0.0])
    rows = []
    for speed in (0.20, -0.15):
        for lateral in (-0.50, 0.0, 0.50):
            tr = Tracker()
            s = sim.begin(c)
            poses = [sim.d.qpos[:3].copy()]
            data = []
            for t in range(60):
                obs = tr.update(sim.depth(80), s)
                pose = np.r_[sim.d.qpos[:2], np.arctan2(sim.rot[1, 0], sim.rot[0, 0])]
                cmd = guide(ref, pose, obs)
                if 10 <= t < 25:
                    cmd += [speed, lateral, 0.0]
                u = constrain(ref, cmd)
                s, _, _, e = sim.advance(t, u)
                poses.append(sim.d.qpos[:3].copy())
                data.append((s, e, u))
                if e[1]:
                    break
            state, events, u = map(np.array, zip(*data))
            rows.append(
                metric(
                    dict(
                        kind=kind,
                        seed=seed,
                        task=c.record(),
                        poses=poses,
                        state=state,
                        events=events,
                        u=u,
                        method=f"pulse_{speed}_{lateral}",
                    )
                )
            )
    write(path, rows)
    return rows


def run():
    torch.set_num_threads(1)
    (RUN / "routes").mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with mp.get_context("fork").Pool(4) as pool:
        rows = []
        for i, group in enumerate(
            pool.imap(routes, [(s, k) for s in SEEDS_TEST for k in KINDS]), 1
        ):
            rows.extend(group)
            if i % 10 == 0:
                print(i, time.monotonic() - start, flush=True)
    table(OUT / "routes.csv", rows)
