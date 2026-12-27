"""Compare two one-shot intervention times on fresh sustained-push scenarios."""

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from liteworld.campaign.authority import collect
from liteworld.campaign.physics import FIXED
from liteworld.campaign.screen import CONTROLLERS, table
from liteworld.campaign.watchdog import persist, read
from liteworld.cc.stats import paired

PROBES = (82, 90)
KEYS = tuple(range(112_000_000, 112_000_032))
LEVEL = 185


def analyze(rows):
    report = {}
    for controller in CONTROLLERS:
        subsets = [
            {r["key"]: r for r in rows if r["controller"] == controller and r["probe"] == p}
            for p in PROBES
        ]
        if any(tuple(sorted(s)) != KEYS for s in subsets):
            raise ValueError("Incomplete timing panels")
        base = np.array([[s[k]["branches"][0]["success"] for k in KEYS] for s in subsets])
        if not np.array_equal(base[0], base[1]):
            raise ValueError("Unmatched no-op continuations")
        saves = (
            np.array([[any(b["success"] for b in s[k]["branches"]) for k in KEYS] for s in subsets])
            - base
        )
        report[controller] = {
            "frozen": float(base[0].mean()),
            "early": [sum(s[k]["early"] for k in KEYS) for s in subsets],
            "saves": saves.sum(axis=1).tolist(),
            "both": int(saves.prod(axis=0).sum()),
            "early_vs_late": paired(saves[0] - saves[1], KEYS, ["force"] * len(KEYS)),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    tasks = {
        (c, p, start): output / f"{c}.{p}.{start}.json"
        for c in CONTROLLERS
        for p in PROBES
        for start in range(0, len(KEYS), 8)
    }
    done = sum(path.exists() for path in tasks.values())
    persist(output / "progress.json", {"count": done, "total": len(tasks)})
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        pending = {
            pool.submit(
                collect,
                c,
                "force",
                [(k, LEVEL) for k in KEYS[start : start + 8]],
                FIXED,
                "development",
                p,
            ): ((c, p, start), path)
            for (c, p, start), path in tasks.items()
            if not path.exists()
        }
        for future in as_completed(pending):
            (_, probe, _), path = pending[future]
            persist(path, [{**r, "probe": probe} for r in future.result()])
            done += 1
            persist(output / "progress.json", {"count": done, "total": len(tasks)})
    trials = [r for path in tasks.values() for r in read(path)]
    verdict = analyze(trials)
    persist(output / "timing.json", verdict)
    table(
        output / "trials.csv",
        [
            {
                "controller": r["controller"],
                "probe": r["probe"],
                "key": r["key"],
                "early": r["early"],
                "baseline": r["branches"][0]["success"],
                "oracle": int(any(b["success"] for b in r["branches"])),
            }
            for r in trials
        ],
    )
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    main()
