"""Post hoc accounting at fixed reached states. Does not select or tune rules."""

import numpy as np

from . import learn
from .film import load_data
from .opportunity import partition
from .report import PRIMARY
from .screen import BASES, OUT, table
from .study import SEEDS, model, read, score


def trace(y, scores, risk, params, action):
    """Classify abstentions by the first stage yielding no action, in execution order."""
    raw = scores.argmax(1)
    feasible, _ = learn._propose(scores, risk, params["risk_cap"])
    np.testing.assert_array_equal(learn.choose(scores, risk, params), action)
    can_save = (y[:, 0] == 0) & (y.max(1) > 0)
    ignored = can_save & (action == 0)
    stages = {
        "no_positive_score": (raw == 0),
        "risk_blocks_all_positive": (raw != 0) & (feasible == 0),
        "below_margin": (feasible != 0),
    }
    result = partition(y, action)
    for label, mask in stages.items():
        result[label] = int((ignored & mask).sum())
    assert sum(result[k] for k in stages) == result["skipped"]
    for label, pick in (("raw", raw), ("feasible", feasible)):
        counts = partition(y, pick)
        result[label + "_saved"] = counts["saved"]
        result[label + "_lost"] = counts["lost"]
    return result


def analyze():
    rows = []
    deploy = read(OUT / "deployment.json")
    for split in ("id", "ood", "sham"):
        a, b = load_data(split + "1"), load_data(split + "2")
        choices = read(OUT / (split + "_choices.json"))
        for seed in SEEDS:
            first, second, row = np.asarray(choices[f"{PRIMARY}_{seed}"]).T
            params = deploy["calibration"][f"static_{seed}"]
            for tick, src, ix, taken in [
                (85, a, np.arange(len(first)), first),
                (105, b, row, second),
            ]:
                d = {k: src[k][ix] for k in ("x", "c")}
                scores = score(model("static", seed), d)
                risk = score(model("static_risk", seed), d)
                for c, base in enumerate(BASES):
                    mask = (d["c"] == c) & ~src["early"][ix]
                    rows.append(
                        dict(
                            split=split,
                            controller=base,
                            tick=tick,
                            seed=seed,
                            **trace(
                                src["full"][ix[mask], :, 0],
                                scores[mask],
                                risk[mask],
                                params,
                                taken[mask],
                            ),
                        )
                    )
    table(OUT / "attrition.csv", rows)


if __name__ == "__main__":
    analyze()
