"""Post-freeze diagnostics. These routines never update parameters or thresholds."""

import time

import numpy as np
import torch

from . import learn
from .film import load_data
from .report import PRIMARY, outcomes
from .screen import BASES, OUT, table
from .stats import _ranking
from .study import SEEDS, model, read, score


def latency():
    """Single CPU thread, batch one, JIT warm, no simulation or data acquisition."""
    torch.set_num_threads(1)
    data = load_data("selection")
    deploy = read(OUT / "deployment.json")
    rows = []
    for seed in SEEDS:
        for name in (
            "risk",
            "standard0",
            "direct1",
            "static",
            "aggregate",
            PRIMARY,
            "aggregate-conservative",
        ):
            arm = name.split("-")[0]
            utility = model("static_risk" if arm == "risk" else arm, seed)
            conservative = name.endswith("-conservative")
            if conservative:
                risk = model(arm + "_risk", seed)
                params = deploy["calibration"][f"{arm}_{seed}"]
            samples = []
            for i in range(-32, len(data["x"])):
                j = i % len(data["x"])
                x, c = data["x"][j : j + 1], data["c"][j : j + 1]
                start = time.perf_counter_ns()
                s = learn.predict(utility, x, c)
                if conservative:
                    learn.choose(s, learn.predict(risk, x, c), params)
                elif arm == "risk":
                    s.argmin(1)
                else:
                    s.argmax(1)
                if i >= 0:
                    samples.append((time.perf_counter_ns() - start) / 1e6)
            rows.append(
                dict(
                    method=name,
                    seed=seed,
                    n=len(samples),
                    p50_ms=np.median(samples),
                    p95_ms=np.percentile(samples, 95),
                    max_ms=max(samples),
                )
            )
    table(OUT / "latency.csv", rows)


def ablate_memory():
    """Read-only post hoc input sensitivity on selection rows. No refitting."""
    val = load_data("selection")
    rows = []
    for seed in SEEDS:
        for arm in ("static", "aggregate", "pilot_gru"):
            m = model(arm, seed)
            original = score(m, val)
            for start, stop in [(33, 45), (9, 21), (0, 6)]:
                x = val["x"].copy()
                x[:, :, start:stop] = m.mu.numpy()[start:stop]
                ablated = score(m, dict(val, x=x))
                for c, base in enumerate(BASES):
                    keep = val["c"] == c
                    scores = original[keep]
                    other = ablated[keep]
                    sd = m.sd.numpy()[start:stop]
                    ratio = val["x"][keep, :, start:stop].std(axis=(0, 1)) / sd
                    rows.append(
                        dict(
                            arm=arm,
                            seed=seed,
                            controller=base,
                            channels=f"{start}-{stop}",
                            n=int(keep.sum()),
                            mean_normalized_sd=ratio.mean(),
                            mean_abs_change=np.abs(scores[:, 1:] - other[:, 1:]).mean(),
                            raw_argmax_changes=int((scores.argmax(1) != other.argmax(1)).sum()),
                        )
                    )
    table(OUT / "memory.csv", rows)


def predictions():
    """Assess decision-time errors on all reachable matched candidate sets."""
    rows = []
    bins = []
    for split in ("id", "ood", "sham"):
        a = load_data(split + "1")
        b = load_data(split + "2")
        choices = read(OUT / (split + "_choices.json"))
        for arm in ("static", "aggregate"):
            for seed in SEEDS:
                label = f"{arm}-conservative_{seed}"
                d = outcomes(a, b, choices[label])
                for tick, src, ix, act in [
                    (85, a, np.arange(len(a["c"])), d["first"]),
                    (105, b, d["row"], d["second"]),
                ]:
                    scores = score(model(arm, seed), src)[ix]
                    probs = score(model(arm + "_risk", seed), src)[ix]
                    for c, base in enumerate(BASES):
                        mask = (a["c"] == c) & ~src["early"][ix]
                        f = src["full"][ix[mask]]
                        y = f[:, :, 4] - f[:, :1, 4]
                        p = probs[mask]
                        r = 1 - f[:, :, 0]
                        s = scores[mask]
                        rank = _ranking(s, y)
                        take = act[mask]
                        raw = s.argmax(1)
                        actual = y[np.arange(len(take)), take]
                        pred = s[np.arange(len(take)), take]
                        active = take != 0
                        meta = dict(split=split, arm=arm, seed=seed, controller=base, tick=tick)
                        rows.append(
                            dict(
                                **meta,
                                n=len(y),
                                brier=np.mean((p - r) ** 2),
                                rmse=np.sqrt(np.mean((s[:, 1:] - y[:, 1:]) ** 2)),
                                tau_b=rank["tau_b"],
                                strict_agreement=rank["strict_agreement"],
                                possible=y.max(1).mean(),
                                raw_gain=y[np.arange(len(raw)), raw].mean(),
                                realized=actual.mean(),
                                active=int(active.sum()),
                                predicted_take=pred[active].mean() if active.any() else None,
                                realized_take=actual[active].mean() if active.any() else None,
                                false=int((active & (actual <= 0)).sum()),
                                missed=int(((y.max(1) > 0) & (actual <= 0)).sum()),
                                total_positive=int((y.max(1) > 0).sum()),
                            )
                        )
                        for i in range(10):
                            cell = np.minimum(9, (p * 10).astype(int)) == i
                            if cell.any():
                                bins.append(
                                    dict(
                                        **meta,
                                        bin=i,
                                        n=int(cell.sum()),
                                        predicted=p[cell].mean(),
                                        observed=r[cell].mean(),
                                    )
                                )
    table(OUT / "prediction.csv", rows)
    table(OUT / "risk_bins.csv", bins)


if __name__ == "__main__":
    import sys

    if "latency" in sys.argv:
        latency()
    elif "memory" in sys.argv:
        ablate_memory()
    else:
        predictions()
