"""Inference at the source episode or paired scene seed level."""

import csv
import hashlib
import json
from collections import defaultdict

import numpy as np

from liteworld.cf.stats import interval
from liteworld.recovery.acquire import ARMS, ROOT
from liteworld.recovery.control import KINDS, METHODS, SEEDS_TEST
from liteworld.recovery.oracle import OUT, RUN, table


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def band(sample):
    return dict(lo=np.quantile(sample, 0.025), hi=np.quantile(sample, 0.975))


def leads():
    data = read("incidents")
    assert len(data) == 123 and sum(int(r["avoid"]) for r in data) == 21
    eligible = {}
    for r in sorted(data, key=lambda r: (int(r["end"]), int(r["tick"]))):
        if r["prior"] == "0" and int(r["end"]) >= 20:
            eligible.setdefault(r["seed"], r["tick"])
    search = read("search")
    source = sorted({r["seed"] for r in search})
    pos = {k: i for i, k in enumerate(source)}
    rng = np.random.default_rng(561)
    boot = rng.integers(len(source), size=(10000, len(source)))
    records = []
    for lead in range(1, 21):
        rows = [r for r in search if int(r["lead"]) == lead]
        fixed = [r for r in rows if eligible.get(r["seed"]) == r["tick"]]
        assert len(fixed) == len(eligible)
        for k in ("bank_saved", "pulse_saved", "cem_saved", "union"):
            a = np.zeros((len(source), 2))
            for r in rows:
                a[pos[r["seed"]]] += [int(r[k]), 1]
            x, n = a[boot].sum(1).T
            rec = dict(
                ms=100 * lead,
                method=k,
                n=len(rows),
                fraction=a[:, 0].sum() / len(rows),
                fixed_n=len(fixed),
                fixed=np.mean([int(r[k]) for r in fixed]),
                **band(x[n > 0] / n[n > 0]),
            )
            records.append(rec)
    return records


def acquisition():
    rows = read("manifest")
    out = []
    for n in [48, 192]:
        for arm in ARMS:
            g = [r for r in rows if int(r["seed"]) < 920000 + n and r["arm"] == arm]
            assert len(g) == n
            out.append(
                dict(
                    arm=arm,
                    sources=n,
                    anchors=n * 5,
                    **{
                        k: sum(int(r[k]) for r in g)
                        for k in ("steps", "valid", "bad", "mixed", "saved")
                    },
                )
            )
        assert len({r["steps"] for r in out[-3:]}) == 1
    return out


def ordering():
    rows = read("pairs")
    rng = np.random.default_rng(300)
    boot = rng.integers(80, size=(10000, 80))

    def scores(m, n):
        a = np.zeros((80, 2))
        for r in rows:
            if r["arm"] == m and int(r["n"]) == n:
                a[int(r["source"]) - 940000] += [float(r["correct"]), float(r["pairs"])]
        x, y = a[boot].sum(1).T
        return a[:, 0].sum() / a[:, 1].sum(), x / y

    out = []
    for n in [48, 192]:
        mean, s = scores("active", n)
        for other in ("uniform", "focus", "prior"):
            b, t = scores(other, n if other != "prior" else 0)
            out.append(
                dict(n=n, other=other, active=mean, baseline=b, difference=mean - b, **band(s - t))
            )
    return out


def contrasts():
    rows = []
    for name, fields, count, origin in [
        ("manifest", ("mixed", "saved"), 192, 920000),
        ("pairs", ("fall_brier", "contact_brier", "regret"), 80, 940000),
    ]:
        data = read(name)
        if name == "pairs":
            data = [r for r in data if int(r["n"]) == 192 or r["arm"] == "prior"]
        for key in fields:

            def get(m):
                a = defaultdict(list)
                for row in data:
                    if row["arm"] == m:
                        a[int(row.get("source", row.get("seed")))].append(float(row[key]))
                return np.array([np.mean(a[origin + i]) for i in range(count)])

            for other in (
                ("uniform", "focus") if name == "manifest" else ("uniform", "focus", "prior")
            ):
                rows.append(dict(metric=key, other=other, **interval(get("active") - get(other))))
    return rows


def controls():
    rows = read("baseline") + read("control")
    routes = read("routes")
    assert len(rows) == 840 and len(routes) == 360
    keys = [
        "success",
        "fall",
        "collision",
        "effective_m",
        "tracking",
        "time_capped",
        "watts",
        "slew",
        "intervention",
        "p50",
        "p95",
    ]
    idx = defaultdict(list)
    by = defaultdict(list)
    for r in rows + routes:
        idx[int(r["seed"]), r["kind"]].append(r)
        if not r["method"].startswith("pulse_"):
            for k in ("all", r["kind"]):
                by[k, r["method"]].append(r)
        if int(r["fall"]) or int(r["collision"]):
            assert (
                float(r["effective_m"]) == int(r["success"]) == 0 and float(r["time_capped"]) == 6
            )
    ceiling = []
    for seed in SEEDS_TEST:
        for kind in KINDS:
            local = idx[seed, kind]
            assert len(local) == 20 and len({r["pair"] for r in local}) == 1
            assert len({(r["method"], r.get("fit")) for r in local}) == 20
            goals = [r["method"] for r in local if int(r["success"])]
            ceiling.append(
                dict(
                    seed=seed,
                    kind=kind,
                    strong=int(any(m in METHODS[:2] for m in goals)),
                    learned=int(any(m in METHODS[2:] for m in goals)),
                    pulse=int(any(m.startswith("pulse_") for m in goals)),
                    union=int(bool(goals)),
                    min_fall=min(int(r["fall"]) for r in local),
                )
            )
    summary = []
    pairs = []
    for k in ("all", *KINDS):
        values = {}
        for m in METHODS:
            g = by[k, m]
            fits = sorted({r["fit"] for r in g})
            assert len(g) == len(fits) * 20 * (3 if k == "all" else 1)
            stats = {}
            for metric in keys:
                a = np.array(
                    [
                        [
                            np.mean(
                                [
                                    float(r[metric])
                                    for r in g
                                    if int(r["seed"]) == seed and r["fit"] == f
                                ]
                            )
                            for seed in SEEDS_TEST
                        ]
                        for f in fits
                    ]
                )
                values[m, metric] = a.mean(0)
                stats[metric] = a.mean()
                if metric in keys[:4]:
                    stats[metric + "_fit_sd"] = a.mean(1).std(ddof=1) if len(fits) > 1 else None
            leads = [float(r["fall_lead"]) for r in g if int(r["fall"])]
            summary.append(
                dict(
                    kind=k,
                    method=m,
                    n=len(g),
                    **stats,
                    falls=len(leads),
                    alerts=sum(x >= 0.3 for x in leads),
                    lead=np.mean(leads) if leads else None,
                )
            )
        for other in METHODS[:-1]:
            for metric in keys:
                pairs.append(
                    dict(
                        kind=k,
                        other=other,
                        metric=metric,
                        **interval(values["active", metric] - values[other, metric]),
                    )
                )
    return summary, pairs, ceiling


def outputs():
    a, b, c = controls()
    return dict(
        summary=a,
        paired=b,
        envelope=c,
        ordering=ordering(),
        allocation=acquisition(),
        contrasts=contrasts(),
        lead_ci=leads(),
    )


def report():
    for name, rows in outputs().items():
        table(OUT / (name + ".csv"), rows)
    from .plots import draw

    draw()


def verify():
    for name, rows in outputs().items():
        stored = read(name)
        assert len(stored) == len(rows)
        for row, other in zip(rows, stored):
            for k, v in row.items():
                if v is None or isinstance(v, str):
                    assert other[k] == (v or "")
                else:
                    assert abs(float(other[k]) - v) < 1e-9
    from liteworld.cf.stats import read as historical

    from .residual import summarize

    gauge = historical("gauge_runs")
    assert len(read("gauge")) == 12
    for r in read("gauge"):
        selected = [q for q in gauge if all(q[k] == r[k] for k in ("kind", "method", "robot"))]
        assert len(selected) == 6
        for k in list(r)[4:]:
            assert abs(float(r[k]) - np.mean([float(q[k]) for q in selected])) < 1e-10
    assert len(read("attribution")) == len(read("continuation")) == 33
    assert sum(int(x["factual"]) for x in read("attribution")) == 0
    assert len(read("search")) == 1033
    assert len(read("predict")) == 63
    secondary = read("residual")
    assert len(secondary) == 120 and len(read("residual_val")) == 48
    assert all(
        a["pair"] == b["pair"]
        and float(a["peak"]) == 0
        and float(b["max_offset"]) <= float(b["peak"])
        for a, b in zip(secondary[::2], secondary[1::2])
    )
    saved = read("residual_paired")
    assert len(saved) == 32
    for row, ref in zip(summarize(secondary), saved):
        for k, v in row.items():
            assert v == ref[k] if isinstance(v, str) else abs(float(ref[k]) - v) < 1e-10
    for r in read("manifest"):
        path = ROOT / (r["seed"] + ".npz")
        if path.exists():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
    for a in ARMS:
        for n in [48, 192]:
            for f in [131, 317, 719]:
                name = f"{a}_{n}_{f}"
                info = json.loads((OUT / (name + ".json")).read_text())
                assert info["updates"] == 12 * n * 5 // 48 and len(info["log"]) == 12
                assert (RUN / (name + ".pt")).is_file()
    if (OUT / "weights.sha256").exists():
        for s in (OUT / "weights.sha256").read_text().splitlines():
            h, p = s.split()
            from pathlib import Path

            assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == h
    print(
        "Verified incidents, steps, model files, 840 control trials, 360 diagnostic routes and paired estimates."
    )
