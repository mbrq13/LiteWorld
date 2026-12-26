"""Secondary study on held-out routes. Change only the PD target after CTS."""

import json
import multiprocessing as mp

import numpy as np
import torch

from liteworld.cf.stats import interval
from liteworld.cf.trials import simulator, trial
from liteworld.recovery.acquire import KINDS, scenario
from liteworld.recovery.oracle import OUT, RUN, table, write


def bias(height, peak):
    return peak * np.clip((0.26 - height) / 0.1, 0, 1) * np.tile([0.0, -0.5, 1.0], 4)


def evaluate(job):
    seed, kind, peak = job
    path = RUN / "residual" / f"{seed}_{kind}_{peak}.json"
    if path.exists():
        return json.loads(path.read_text())
    sim = simulator("cts150")
    offsets = []

    def residual():
        # CourseSim.reset uses four settling ticks before t=0.
        v = bias(sim.height, peak) if sim.d.time >= 0.4 - 1e-8 else np.zeros(12)
        offsets.append(float(v[2]))
        return v

    sim.target_residual = residual
    try:
        r = trial(("cts150", kind, seed, "Guard", 0, "base"), scenario=scenario(seed, kind))
    finally:
        sim.target_residual = None
    r.pop("ms")
    r.update(peak=peak, mean_offset=float(np.mean(offsets[20:])), max_offset=max(offsets))
    write(path, r)
    return r


def utility(r):
    return (
        r["success"]
        - 0.5 * r["fall"]
        - 0.25 * r["collision"]
        + 0.12 * r["effective_m"] / 4.1
        - 0.1 * r["tracking"]
    )


def summarize(rows):
    out = []
    for kind in ("all", *KINDS):
        for metric in (
            "success",
            "fall",
            "effective_m",
            "tracking",
            "collision",
            "work_J",
            "watts",
            "time_capped",
        ):
            g = [r for r in rows if kind in ("all", r["kind"])]
            a = np.array([float(r[metric]) for r in g]).reshape(20, -1, 2).mean(1)
            out.append(
                dict(
                    kind=kind,
                    metric=metric,
                    guard=a[:, 0].mean(),
                    residual=a[:, 1].mean(),
                    **interval(a[:, 1] - a[:, 0]),
                )
            )
    return out


def run():
    (RUN / "residual").mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(4) as pool:
        val = pool.map(
            evaluate,
            [
                (s, k, p)
                for s in range(960000, 960008)
                for k in ("support", "traction")
                for p in (0.0, 0.15, 0.30)
            ],
            chunksize=1,
        )
        table(OUT / "residual_val.csv", val)
        scores = {
            p: np.mean([utility(r) for r in val if r["peak"] == p]) for p in (0.0, 0.15, 0.30)
        }
        best = max((0.15, 0.30), key=scores.get)
        write(OUT / "residual_choice.json", dict(selected=best, scores=scores))
        print(scores, best, flush=True)
        rows = pool.map(
            evaluate,
            [(s, k, p) for s in range(970000, 970020) for k in KINDS for p in (0.0, best)],
            chunksize=1,
        )
    assert all(a["pair"] == b["pair"] for a, b in zip(rows[::2], rows[1::2]))
    table(OUT / "residual.csv", rows)
    table(OUT / "residual_paired.csv", summarize(rows))
