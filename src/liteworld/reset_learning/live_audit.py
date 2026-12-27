"""Execute purchased continuations after reloading serialized reached states."""

import argparse
from pathlib import Path

import numpy as np

from liteworld.campaign.watchdog import persist

from .acquisition import Purchase, ReplayPool, acquire
from .collect import simulator, unpack
from .diagnostic import acquired_rows, data
from .sim import END


class PhysicalPool(ReplayPool):
    def __init__(self, rows, directory):
        super().__init__(rows)
        self.directory = directory
        self.first_key = self.keys.min()

    def restore(self, sim, row, stage):
        key = row["key"]
        idx = (key - self.first_key) // 8 * 8
        archive = self.directory / f"{row['policy']}.{idx:04}.npz"
        with np.load(archive, allow_pickle=False) as stored:
            snap = unpack([stored[f"{key}_{stage}_{i}"] for i in range(11)], row["policy"])
        sim.restore(snap)

    def purchase(self, chosen, probability):
        if not self.available[chosen].all() or len(set(chosen)) != len(chosen):
            raise ValueError("Duplicate physical purchase")
        indices = (2 * chosen[:, None] + np.arange(2)).ravel()
        actual = []
        steps = 0
        costs = []
        for i in indices:
            row = self._rows[i]
            sim = simulator(row["policy"])
            results = []
            before = steps
            for stage, release in (("start", True), ("15", True), ("30", True), ("30", False)):
                self.restore(sim, row, stage)
                steps += 10 * (END - sim._trial.tick)
                if release:
                    sim.release()
                sim.run(END)
                results.append(sim.outcome())
            if results != row["outcomes"]:
                raise ValueError(f"Restored outcome differs for {row['policy']} {row['key']}")
            actual.append([r["success"] for r in results])
            costs.append(steps - before)
        self.available[chosen] = False
        y = np.asarray(actual)
        return Purchase(
            chosen,
            self.history[indices],
            y[:, 1:3],
            y[:, 2:],
            self.eligible[indices],
            steps,
            np.asarray(probability),
            np.asarray(costs).reshape(-1, 2).sum(1),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = data(args.train)
    results = {}
    for strategy in ("uniform", "sensitivity"):
        physical = PhysicalPool(rows, args.train)
        runtime = acquire(physical, strategy, 11, 16)
        recorded = acquire(ReplayPool(rows), strategy, 11, 16)
        for a, b in zip(runtime, recorded):
            for field in ("selected", "eligible", "release", "continue_", "probabilities"):
                np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
            if a.steps != b.steps:
                raise ValueError("Measured physical cost differs from acquisition accounting")
        results[strategy] = acquired_rows(runtime)
    persist(args.output, results)


if __name__ == "__main__":
    main()
