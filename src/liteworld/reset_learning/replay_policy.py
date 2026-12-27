"""Verify decisions in live control against the cached duration tree."""

import argparse
from pathlib import Path

import numpy as np

from liteworld.campaign.watchdog import persist

from .collect import simulator
from .diagnostic import data, predict, select
from .sim import DURATIONS, END, Scenario


def replay(model, row):
    spec = Scenario(**row["scenario"])
    sim = simulator(row["policy"])
    sim.configure(spec)
    sim.run(spec.start)
    sim.arm(45)
    chosen = 3
    for stage, duration in enumerate((15, 30)):
        sim.run(spec.start + duration)
        history = sim.history()
        np.testing.assert_array_equal(
            history, np.asarray(row["history"][stage + 1], dtype=np.float32)
        )
        # The single stage score uses its causal row only. The duplicated
        # tensor supplies the fixed stage axis required by the ridge head.
        probe = {"history": [history.tolist()] * 3}
        advantage = predict(model, [probe], "delta")[0, stage]
        if sim.outcome()["fall"] >= 0 or advantage <= 0.02:
            chosen = stage + 1
            sim.release()
            break
    sim.run(END)
    expected = select(row, predict(model, [row], "delta")[0])
    observation = sim.outcome()
    if chosen != expected or observation != row["outcomes"][chosen]:
        raise ValueError(f"Live decision diverged on {row['policy']}, {row['key']}")
    return {
        "key": row["key"],
        "policy": row["policy"],
        "duration": DURATIONS[chosen],
        "success": observation["success"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(
        args.diagnostic / "fits" / "sensitivity.delta.96.11.npz", allow_pickle=False
    ) as saved:
        model = tuple(saved[k] for k in ("center", "scale", "weights"))
    # Fixed validation subsample for execution parity, with no model selection.
    rows = sorted(data(args.diagnostic / "validation"), key=lambda r: (r["key"], r["policy"]))
    persist(args.output, [replay(model, row) for row in rows[:24]])


if __name__ == "__main__":
    main()
