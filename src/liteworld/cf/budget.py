"""Secondary sensitivity study at equal simulation cost and window count."""

import numpy as np

from liteworld.cf.data import OUT, ROOT, write
from liteworld.cf.model import conventional, dataset
from liteworld.cf.train import SEEDS, fit
from liteworld.v2.data import manifest


def train_budget():
    budget = 0
    for path in manifest("full")["train"]:
        with np.load(path) as d:
            budget += len(d["u"]) + 4
    used = 0
    n = 0
    for path in sorted((ROOT / "train").glob("*.npz")):
        with np.load(path) as d:
            ticks = d["y"][..., 14]
            incremental = int(ticks.sum() + ticks[0, 0].sum() + len(d["events"]) + 4)
        if used + incremental > budget:
            break
        used += incremental
        n += 1
    write(
        OUT / "budget.json", dict(ordinary_ticks=budget, cf_ticks=used, episodes=n, windows=n * 48)
    )
    a = dataset("train", n)
    b = dataset("val")
    obs = tuple(x[: n * 48] for x in conventional())
    for seed in SEEDS:
        for name in ["costCF", "costObs"]:
            fit(name, seed, a, b, obs)


def compare():
    from liteworld.cf.stats import interval
    from liteworld.cf.trials import CASES, suite, table

    seeds = range(860000, 860020)
    jobs = [
        ("cts150", k, s, m, f, "mean")
        for s in seeds
        for k in CASES
        for f in SEEDS
        for m in ("costCF", "costObs")
    ]
    rows = suite("cost_control", jobs)
    assert all(a["pair"] == b["pair"] for a, b in zip(rows[::2], rows[1::2]))
    report = []
    for key in (
        "success",
        "fall",
        "collision",
        "effective_m",
        "tracking",
        "time_capped",
        "watts",
        "over_depth",
    ):
        a = np.array([r[key] for r in rows]).reshape(len(seeds), len(CASES), len(SEEDS), 2).mean(1)
        cf, obs = a.mean((0, 1))
        sd = a.mean(0).std(0, ddof=1)
        report.append(
            dict(
                metric=key,
                cf=cf,
                obs=obs,
                cf_fit_sd=sd[0],
                obs_fit_sd=sd[1],
                **interval((a[:, :, 0] - a[:, :, 1]).mean(1)),
            )
        )
    table(OUT / "cost_paired.csv", report)
