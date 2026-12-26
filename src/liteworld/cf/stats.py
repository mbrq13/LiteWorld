"""Seed-cluster contrasts and full per-controller evidence."""

import csv
import json

import numpy as np

from liteworld.cf.data import OUT, RUN
from liteworld.cf.trials import jobs
from liteworld.v2.diagnostics import table


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def interval(values):
    a = np.asarray(values)
    b = np.random.default_rng(922).choice(a, (10000, len(a))).mean(1)
    return dict(mean=a.mean(), lo=np.quantile(b, 0.025), hi=np.quantile(b, 0.975))


def avg(rows, k):
    a = [r[k] for r in rows if r[k] is not None]
    return np.mean(a) if a else None


METRICS = "success fall collision effective_m tracking x_m vx vy yaw unstable time_capped goal_time fail_s adapt_s freq over_depth intervention fallback work_J watts slew fall_lead contact_lead".split()


def internal(transfer=False):
    tag = "transfer" if transfer else "internal"
    mode = json.loads((OUT / "selection.json").read_text())["selected"]
    rows = []
    for group in ["transfer"] if transfer else ["baselines", "learned"]:
        for j in jobs(group, mode):
            rows.append(json.loads((RUN / group / ("_".join(map(str, j)) + ".json")).read_text()))
    cases = sorted(set(r["kind"] for r in rows))
    methods = sorted(set(r["method"] for r in rows))
    seeds = sorted(set(r["seed"] for r in rows))
    for s in seeds:
        for c in cases:
            assert len(set(r["pair"] for r in rows if r["seed"] == s and r["kind"] == c)) == 1
    out = []
    pairs = []
    for c in ["all"] + cases:
        subset = [r for r in rows if c == "all" or r["kind"] == c]
        scores = {}
        for m in methods:
            group = [r for r in subset if r["method"] == m]
            fs = sorted(set(r["fit"] for r in group))
            lat = np.concatenate([r["ms"] for r in group])
            row = dict(
                kind=c,
                method=m,
                n=len(group),
                models=len(fs),
                p50=np.median(lat),
                p95=np.percentile(lat, 95),
                late=int((lat > 100).sum()),
            )
            for k in METRICS:
                row[k] = avg(group, k)
                if k in ("goal_time", "fail_s", "contact_lead", "fall_lead"):
                    continue
                a = np.array(
                    [
                        [
                            avg([r for r in group if r["seed"] == s and r["fit"] == f], k)
                            for s in seeds
                        ]
                        for f in fs
                    ]
                )
                scores[m, k] = a.mean(0)
                row[k + "_sd"] = np.std(a.mean(0), ddof=1)
                row[k + "_fit_sd"] = np.std(a.mean(1), ddof=1) if len(fs) > 1 else None
            out.append(row)
        contrasts = [("hybrid", m) for m in methods if m != "hybrid"]
        if not transfer:
            contrasts += [("direct", m) for m in ("ordinary", "unranked", "Depth", "Guard")] + [
                ("latent", "ordinary"),
                ("unranked", "ordinary"),
            ]
        for left, r in contrasts:
            for k in (
                "success",
                "fall",
                "collision",
                "effective_m",
                "tracking",
                "time_capped",
                "intervention",
                "unstable",
                "watts",
            ):
                pairs.append(
                    dict(
                        kind=c,
                        left=left,
                        right=r,
                        metric=k,
                        n_seeds=len(seeds),
                        **interval(scores[left, k] - scores[r, k]),
                    )
                )
    table(OUT / f"{tag}_summary.csv", out)
    table(OUT / f"{tag}_paired.csv", pairs)
    front = []
    for r in out:
        if r["kind"] != "all":
            continue
        dominates = [
            b["method"]
            for b in out
            if b["kind"] == "all"
            and b["fall"] <= r["fall"]
            and b["effective_m"] >= r["effective_m"]
            and (b["fall"] < r["fall"] or b["effective_m"] > r["effective_m"])
        ]
        front.append(
            dict(
                method=r["method"],
                fall=r["fall"],
                progress=r["effective_m"],
                pareto=int(not dominates),
                dominators=" ".join(dominates),
            )
        )
    table(OUT / f"{tag}_pareto.csv", front)


def external():
    raw = []
    for p in sorted((OUT / "gauge").glob("*.json")):
        r = json.loads(p.read_text())
        scores = r.pop("official")
        terms = scores["target_pos_velocity"]
        r.update({k: v["mean"] for k, v in terms.items()})
        r["terrain_quality_score"] = float(
            scores["summary"]["terrain_quality_score"]["mean"].split()[0]
        )
        raw.append(r)
    assert len(raw) == 72
    table(OUT / "gauge_runs.csv", raw)
    paired = []
    for robot in ("go2", "go2_moe"):
        a, b = [
            [r for r in raw if r["robot"] == robot and r["method"] == m] for m in ("base", "filter")
        ]
        assert len(a) == len(b) == 18
        for left, r in zip(a, b):
            assert all(left[k] == r[k] for k in ["kind", "level", "seed", "mass", "friction"])
        for k in list(a[0])[list(a[0]).index("interventions") + 1 :]:
            delta = np.array([r[k] - left[k] for left, r in zip(a, b)])
            # terrain by level blocks, averaged over the fixed three randomizations
            paired.append(
                dict(
                    robot=robot,
                    metric=k,
                    base=avg(a, k),
                    filtered=avg(b, k),
                    **interval(delta.reshape(6, 3).mean(1)),
                )
            )
    table(OUT / "gauge_paired.csv", paired)
