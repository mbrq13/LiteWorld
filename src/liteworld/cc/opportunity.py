"""Exploratory breakdown after the ID run. Never changes the primary analysis."""

import numpy as np

from .film import load_data
from .report import PRIMARY, outcomes, stack
from .screen import BASES, OUT, table
from .stats import _intervals
from .study import SEEDS, read


def partition(y, action):
    """Count success opportunities on matched branches, including failed takeovers."""
    nominal = y[:, 0].astype(bool)
    hit = y[np.arange(len(y)), action].astype(bool)
    can_save = ~nominal & y.any(1)
    saved = ~nominal & hit
    skipped = can_save & (action == 0)
    wrong = can_save & (action != 0) & ~hit
    lost = nominal & ~hit
    np.testing.assert_array_equal(can_save, skipped | wrong | saved)
    assert saved.sum() - lost.sum() == hit.sum() - nominal.sum()
    return dict(
        n=len(y),
        available=int(can_save.sum()),
        saved=int(saved.sum()),
        skipped=int(skipped.sum()),
        unsuccessful_action=int(wrong.sum()),
        lost=int(lost.sum()),
        no_success_in_bank=int((~y.any(1)).sum()),
    )


def contrasts(split, x, y):
    """Compare the selective rule to risk under common scenarios and fit seeds."""
    for k in ("key", "kind", "c"):
        np.testing.assert_array_equal(x[k], y[k])
    metrics = ["success", "survival", "return", "error", "energy", "any_action", "actions"]
    for d in (x, y):
        d["actions"] = d["active1"].astype(int) + d["active2"]
    delta = np.column_stack([x[k].astype(float) - y[k] for k in metrics])
    for c, base in enumerate((*BASES, "both")):
        mask = np.ones(len(delta), bool) if base == "both" else x["c"] == c
        ci = _intervals(delta[mask], x["key"][mask], x["kind"][mask])
        for k, bounds in zip(metrics, ci):
            yield dict(split=split, controller=base, metric=k, **bounds)


def analyze():
    rows, paired = [], []
    for split in ("id", "ood", "sham"):
        a, b = load_data(split + "1"), load_data(split + "2")
        choices = read(OUT / (split + "_choices.json"))
        groups = {}
        for method in (PRIMARY, "aggregate-conservative", "static", "risk"):
            runs = []
            for seed in SEEDS:
                d = outcomes(a, b, choices[f"{method}_{seed}"])
                runs.append(d)
                for t, src, index, act in [
                    (85, a, np.arange(len(a["key"])), d["first"]),
                    (105, b, d["row"], d["second"]),
                ]:
                    for c, base in enumerate(BASES):
                        for k in np.unique(a["kind"]):
                            mask = (a["c"] == c) & (a["kind"] == k) & ~src["early"][index]
                            rows.append(
                                dict(
                                    split=split,
                                    method=method,
                                    seed=seed,
                                    tick=t,
                                    controller=base,
                                    kind=k,
                                    **partition(src["full"][index[mask], :, 0], act[mask]),
                                )
                            )
            groups[method] = stack(runs)
        paired.extend(contrasts(split, groups[PRIMARY], groups["risk"]))
    table(OUT / "opportunity.csv", rows)
    table(OUT / "selective_vs_risk.csv", paired)


if __name__ == "__main__":
    analyze()
