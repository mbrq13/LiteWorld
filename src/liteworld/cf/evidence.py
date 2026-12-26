"""Out-of-sample evaluation of all alternatives, never queried in control."""

import json

import numpy as np
import torch

from liteworld.cf.control import forecast
from liteworld.cf.data import OUT, ROOT, H
from liteworld.cf.model import dataset
from liteworld.cf.train import METHODS, SEEDS
from liteworld.v2.diagnostics import rates, table


def pair_score(p, y):
    valid = y[:, :, None] > y[:, None, :]
    diff = p[:, :, None] - p[:, None, :]
    return np.where(valid, (diff > 0) + 0.5 * (diff == 0), 0).sum() / max(1, valid.sum())


def outcomes(y):
    events = y[..., 9:12].max(-2)
    fail = events[..., 1:].max(-1)
    advance = np.zeros_like(fail)
    advance[:] = y[:, :, -1, 12] * (1 - fail)
    penalty = fail * 2 - advance.clip(-0.9, 0.9)
    return events, fail, advance, penalty


def facts(split):
    rows = []
    previous = []
    seen = set()
    for path in sorted((ROOT / split).glob("*.npz")):
        with np.load(path) as rec:
            task = json.loads(str(rec["task"]))
            seed = task["seed"]
            assert tuple(task["physics"]) not in seen
            seen.add(tuple(task["physics"]))
            ticks = rec["t"]
            y = rec["y"]
            prior = rec["events"]
            events, fail, advance, penalty = outcomes(y)
            for k, t in enumerate(ticks):
                previous.append(prior[:t].any(0))
                for j, cmd in enumerate(rec["u"][k]):
                    series = y[k, j]
                    n = int(series[:, 14].sum())
                    hits = np.flatnonzero(series[:, 10:12].any(1))
                    unstable = np.flatnonzero(series[:, 9])
                    recover = None
                    if len(unstable):
                        start = unstable[0]
                        for i in range(start + 1, n - 1):
                            if not series[i : i + 2, 9:12].any():
                                recover = float((i + 1 - start) * 0.1)
                                break
                    rows.append(
                        dict(
                            seed=seed,
                            kind=task["kind"],
                            tick=t,
                            sampling="uniform" if k < 4 else "focus",
                            option=j,
                            vx=cmd[0],
                            vy=cmd[1],
                            yaw=cmd[2],
                            ticks=n,
                            unstable=int(events[k, j, 0]),
                            fall=int(events[k, j, 1]),
                            contact=int(events[k, j, 2]),
                            failure_s=0.1 * (hits[0] + 1) if len(hits) else None,
                            recovered_s=recover,
                            dx=series[n - 1, 12],
                            effective_m=advance[k, j],
                            oracle=int(j == penalty[k].argmin()),
                        )
                    )
    table(OUT / f"{split}_branches.csv", rows)
    return np.stack(previous)


@torch.inference_mode()
def diagnose(split):
    torch.set_num_threads(1)
    prior = facts(split)
    x, u, y = dataset(split)
    a = x.repeat_interleave(6, 0)
    b = u.flatten(0, 1)[:, None].expand(-1, H, -1)
    arr = y.numpy()
    events, fail, advance, penalty = outcomes(arr)
    results = []
    records = []
    selected = []
    for name in METHODS + ["hybrid", "costCF", "costObs"]:
        for seed in SEEDS:
            p, s, unc = forecast(name, seed, a, b)
            p = p.numpy().reshape(-1, 6, 3)
            s = s.numpy().reshape(-1, 6, H, 11)
            for j, event in enumerate(["instability", "fall", "contact"]):
                mask = ~prior[:, j] if j == 2 else np.ones(len(arr), bool)
                pred = p[mask, :, j]
                label = events[mask, :, j]
                results.append(
                    dict(
                        method=name,
                        seed=seed,
                        event=event,
                        pair_acc=pair_score(pred, label),
                        **rates(pred.ravel(), label.ravel(), 0.2),
                    )
                )
            valid = arr[..., 14]
            risk = p[..., 1] + 0.7 * p[..., 2] + 0.18 * p[..., 0]
            take = (risk - 0.085 * s[:, :, -1, 9]).argmin(1)
            idx = np.arange(len(x))
            for pos, i in enumerate(take):
                selected.append(
                    dict(
                        method=name,
                        seed=seed,
                        episode=pos // 8,
                        state=pos % 8,
                        option=i,
                        failure=fail[pos, i],
                        effective=advance[pos, i],
                    )
                )
            dx = arr[:, :, -1, 14] > 0
            records.append(
                dict(
                    method=name,
                    seed=seed,
                    pair_acc=pair_score(risk, fail),
                    choice_failure=fail[idx, take].mean(),
                    effective_m=advance[idx, take].mean(),
                    vx_rmse=np.sqrt((((s[..., 0] - arr[..., 0]) ** 2) * valid).sum() / valid.sum()),
                    dx_rmse=np.sqrt(((s[:, :, -1, 9] - arr[:, :, -1, 12])[dx] ** 2).mean()),
                    uncertainty=unc.mean().item(),
                )
            )
    for name, take in [
        ("oracle", penalty.argmin(1)),
        ("nominal", np.zeros(len(x), int)),
        ("brake", np.ones(len(x), int)),
    ]:
        records.append(
            dict(
                method=name,
                seed=0,
                pair_acc=None,
                choice_failure=fail[idx, take].mean(),
                effective_m=advance[idx, take].mean(),
                vx_rmse=None,
                dx_rmse=None,
                uncertainty=None,
            )
        )
    table(OUT / f"{split}_risk.csv", results)
    table(OUT / f"{split}_choice.csv", records)
    table(OUT / f"{split}_selected.csv", selected)


@torch.inference_mode()
def contrasts():
    """Compare pair concordance with whole-source resampling and action allocation."""
    torch.set_num_threads(1)
    x, u, y = dataset("test")
    events, fail, advance, _ = outcomes(y.numpy())
    mask = fail[:, :, None] > fail[:, None, :]
    denom = mask.reshape(-1, 8 * 36).sum(-1)
    samples = np.random.default_rng(922).integers(0, len(denom), size=(10000, len(denom)))
    totals = {}
    rows = []
    for name in ["ordinary", "direct", "latent", "hybrid", "unranked", "costCF", "costObs"]:
        stats = []
        for seed in SEEDS:
            p, s, _ = forecast(
                name, seed, x.repeat_interleave(6, 0), u.flatten(0, 1)[:, None].expand(-1, H, -1)
            )
            risk = p.numpy().reshape(-1, 6, 3) @ np.array([0.18, 1.0, 0.7])
            diff = risk[:, :, None] - risk[:, None, :]
            hit = (mask * ((diff > 0) + 0.5 * (diff == 0))).reshape(-1, 8 * 36).sum(-1)
            take = (risk - 0.085 * s[:, -1, 9].numpy().reshape(-1, 6)).argmin(1)
            # Exact marginal allocation null. Preserve frequencies separately by sixth option.
            grouped = np.unique(u[:, -1].numpy()[:, 1:], axis=0, return_inverse=True)[1]
            null = np.empty_like(fail)
            for group in np.unique(grouped):
                use = grouped == group
                null[use] = np.bincount(take[use], minlength=6) / use.sum()
            pick = np.eye(6)[take]
            stats.append(
                np.stack(
                    [
                        hit,
                        ((pick - null) * fail).reshape(-1, 48).sum(-1) / 8,
                        ((pick - null) * advance).reshape(-1, 48).sum(-1) / 8,
                    ]
                )
            )
        totals[name] = np.mean(stats, 0)
    for left, r in [
        ("direct", "ordinary"),
        ("direct", "unranked"),
        ("costCF", "costObs"),
        ("latent", "ordinary"),
        ("hybrid", "ordinary"),
    ]:
        delta = totals[left][0] - totals[r][0]
        boots = delta[samples].sum(1) / denom[samples].sum(1)
        rows.append(
            dict(
                model=left,
                reference=r,
                metric="concordance",
                mean=delta.sum() / denom.sum(),
                lo=np.quantile(boots, 0.025),
                hi=np.quantile(boots, 0.975),
            )
        )
    for name, vals in totals.items():
        for metric, v in zip(["failure", "effective_m"], vals[1:]):
            boots = v[samples].mean(1)
            rows.append(
                dict(
                    model=name,
                    reference="fixed_marginal",
                    metric=metric,
                    mean=v.mean(),
                    lo=np.quantile(boots, 0.025),
                    hi=np.quantile(boots, 0.975),
                )
            )
    table(OUT / "allocation.csv", rows)
