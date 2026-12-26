"""Use the existing Guard CEM and motion model with a replaceable hazard estimate."""

import numpy as np
import torch

from liteworld.cf.control import forecast
from liteworld.cf.data import OUT, H, write
from liteworld.cf.model import inputs
from liteworld.cf.stats import interval
from liteworld.cf.train import SEEDS
from liteworld.v2.diagnostics import table


class Rescore:
    def __init__(self, planner, method, seed, weight):
        self.original = planner.net
        self.spec = self.original.spec
        self.method = method
        self.seed = seed
        self.planner = planner
        planner.net = self
        planner.method = "V2-R"
        planner.weight = float(weight)
        planner.risk = self.risk
        self.radius = planner.radius

    def encode(self, h, d):
        return self.original.encode(h, d)

    def rollout(self, start, z, u):
        states, _, g = self.original.rollout(start, z, u)
        risk, _, _ = forecast(self.method, self.seed, self.x.expand(len(u), -1), u[:, :H])
        return states, risk, g

    def risk(self, prob):
        return prob

    def plan(self, history, images, ref, pose, obstacle):
        self.x = torch.from_numpy(inputs(history, images, np.array([9]))).float()
        return self.planner.plan(history, images, ref, pose, obstacle)


def run():
    from liteworld.cf.trials import suite

    val = suite(
        "inside_val",
        [
            ("cts150", k, s, "cem_direct", 131, w)
            for k in ("weak", "mixed")
            for s in range(840000, 840006)
            for w in (0.2, 0.6, 1.0)
        ],
    )
    costs = {
        w: float(
            np.mean(
                [
                    r["success"]
                    - 0.5 * r["fall"]
                    - 0.25 * r["collision"]
                    + 0.12 * r["effective_m"] / 4.1
                    - 0.1 * r["tracking"]
                    for r in val
                    if r["mode"] == w
                ]
            )
        )
        for w in (0.2, 0.6, 1.0)
    }
    best = max(costs, key=costs.get)
    print(costs, best, flush=True)
    write(OUT / "inside_choice.json", dict(scores=costs, weight=best))
    methods = [("Guard", 0), ("V2-R", 0)] + [
        ("cem_" + m, f) for m in ["ordinary", "direct", "unranked"] for f in SEEDS
    ]
    rows = suite(
        "inside",
        [
            ("cts150", k, s, m, f, best if f else "base")
            for s in range(850000, 850020)
            for k in ("mixed", "weak")
            for m, f in methods
        ],
    )
    report(rows)


def report(rows):
    out = []
    for k in ("mixed", "weak", "all"):
        for metric in [
            "success",
            "fall",
            "collision",
            "tracking",
            "effective_m",
            "watts",
            "time_capped",
        ]:

            def scores(m):
                return np.array(
                    [
                        np.mean(
                            [
                                r[metric]
                                for r in rows
                                if r["seed"] == s and r["method"] == m and k in ("all", r["kind"])
                            ]
                        )
                        for s in range(850000, 850020)
                    ]
                )

            a = scores("cem_direct")
            for name in ("Guard", "V2-R", "cem_ordinary", "cem_unranked"):
                b = scores(name)
                out.append(
                    dict(
                        kind=k,
                        metric=metric,
                        direct=a.mean(),
                        other=name,
                        baseline=b.mean(),
                        **interval(a - b),
                    )
                )
    table(OUT / "inside_paired.csv", out)
