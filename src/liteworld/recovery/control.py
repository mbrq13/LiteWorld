"""Closed-loop comparison through the same Guard CEM interface as the prior."""

import json
import multiprocessing as mp
import time
from functools import lru_cache

import numpy as np
import torch

from liteworld.cf.inside import Rescore
from liteworld.cf.trials import factory, table, trial, write
from liteworld.recovery.acquire import ARMS, KINDS, scenario
from liteworld.recovery.learn import SEEDS, model, predict
from liteworld.recovery.oracle import OUT, RUN

METHODS = ("Guard", "V2-R", "prior", *ARMS)
SEEDS_TEST = range(950000, 950020)
cached = lru_cache(None)(model)


class Overlay(Rescore):
    def rollout(self, start, z, u):
        states, _, g = self.original.rollout(start, z, u)
        net, cal = cached(self.method, 192, self.seed)
        risk, _ = predict(net, cal, self.x.expand(len(u), -1), u[:, :6])
        return states, risk, g


def one(job):
    method, fit, seed, kind = job
    path = RUN / "trials" / ("_".join(map(str, job)) + ".json")
    if not path.exists():
        controller = None
        if fit:
            controller = Overlay(factory("Guard", seed, 0.45, 0.25), method, fit, 1.0)
        row = trial(
            ("cts150", kind, seed, method, fit, "base"),
            scenario=scenario(seed, kind),
            controller=controller,
        )
        row["p50"], row["p95"] = np.percentile(row.pop("ms"), [50, 95])
        write(path, row)
    return json.loads(path.read_text())


def run(phase):
    torch.set_num_threads(1)
    (RUN / "trials").mkdir(exist_ok=True, parents=True)
    methods = METHODS[:3] if phase == "baseline" else ARMS
    jobs = [
        (m, f, s, k)
        for s in SEEDS_TEST
        for k in KINDS
        for m in methods
        for f in ([0] if m in METHODS[:2] else SEEDS)
    ]
    start = time.monotonic()
    with mp.get_context("fork").Pool(4) as pool:
        rows = []
        for i, r in enumerate(pool.imap_unordered(one, jobs), 1):
            rows.append(r)
            if i % 20 == 0:
                print(phase, i, len(jobs), time.monotonic() - start, flush=True)
    table(
        OUT / (phase + ".csv"),
        sorted(rows, key=lambda r: (r["seed"], r["kind"], r["method"], r["fit"])),
    )
