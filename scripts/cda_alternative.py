"""Bounded development search over phase-dependent Go2 foot placement."""

import argparse
import csv
import time
from collections import defaultdict
from itertools import islice, product

import numpy as np
import torch
from cda_physics import continuation, match

from liteworld.campaign.physics import FIXED, ClippedSim, demand_nm, stance_weight
from liteworld.cc.sim import _HOME, _PULSE

# Three signs determine hip sweep, thigh sweep and leg extension in radians.
GRID = {f"sweep_{i}": signs for i, signs in enumerate(product((-1, 1), repeat=3))}


class SweepSim(ClippedSim):
    def pulse(self, end, name):
        if name not in GRID:
            return super().pulse(end, name)
        t = self._trial
        if t.tick < t.until or end <= t.tick:
            raise ValueError("Overlapping or empty pulse")
        t.maneuver, t.until = name, t.tick + _PULSE
        t.count += 1
        self.run(end)

    def _step(self, target):
        t = self._trial
        if t.maneuver in GRID:
            h, p, e = GRID[t.maneuver]
            # Recompute phase every 20 ms from the acting policy, without contacts.
            phase = 2 * stance_weight(demand_nm(t.frames[-1], t.last)) - 1
            delta = np.empty((4, 3), dtype=np.float32)
            delta[:, 0] = 0.14 * h * phase
            delta[:, 1] = 0.12 * p * phase - 0.08 * e
            delta[:, 2] = 0.16 * e
            if not np.max(np.abs(delta)) <= 0.200001:
                raise AssertionError("Joint offset out of bounds")
            t.last = t.last + 4 * delta.ravel()
            target = _HOME + 0.25 * t.last
        super()._step(target)


def jobs():
    # Paired core, then extra MoE draws. Never choose a key by its outcome.
    for i in range(8):
        for policy in ("moe", "cts") if i < 4 else ("moe",):
            yield policy, "force", 165, 113_000_000 + i
            if i % 2 == 0:
                yield policy, "actuator", 0.60, 113_010_000 + i // 2


def evaluate(s, kind, level, key):
    s.reset(kind, level, key)
    s.run(85)
    anchor = s.snapshot()
    early = s.metrics()["fall"] >= 0
    bank = ("noop",) if early else (*FIXED, *GRID)
    rows = []
    for action in bank:
        s.restore(anchor)
        rows.append(
            dict(
                policy=s.controller,
                kind=kind,
                level=level,
                key=key,
                early=int(early),
                **continuation(s, action),
            )
        )
        if action == "noop":
            reference = s.snapshot(), s.metrics(), s.history()
    s.reset(kind, level, key)
    s.run(185)
    match(s, *reference)
    return rows


def run(path, limit):
    start = time.monotonic()
    sims = {p: SweepSim(p) for p in ("moe", "cts")}
    with open(path, "x", newline="") as f:
        writer = None
        for policy, kind, level, key in islice(jobs(), limit):
            if time.monotonic() - start > 208:
                break
            rows = evaluate(sims[policy], kind, level, key)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            print(policy, kind, key, round(time.monotonic() - start, 1), flush=True)


def summarize(path):
    draws = defaultdict(dict)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            draws[row["policy"], row["kind"], int(row["key"])][row["action"]] = row
    counts = defaultdict(list)
    for (policy, kind, key), bank in draws.items():
        expected = ("noop",) if int(bank["noop"]["early"]) else (*FIXED, *GRID)
        if tuple(bank) != expected:
            raise ValueError("Incomplete bank")
        wins = {a for a, r in bank.items() if int(r["success"])}
        base = "noop" in wins
        fixed = bool(wins.intersection(FIXED))
        grid = bool(wins.intersection(GRID))
        counts[policy, kind].append(
            (
                1,
                base,
                fixed and not base,
                grid and not base,
                grid and not fixed,
                len(wins.intersection(GRID)) if not base else 0,
                len(GRID.keys() - wins) if base else 0,
            )
        )
        print(
            policy,
            kind,
            key,
            "nominal",
            int(base),
            "fixed wins",
            sorted(wins.intersection(FIXED[1:])),
            "sweep wins",
            sorted(wins.intersection(GRID)),
        )
    print("policy kind n nominal fixed_saves grid_saves extra grid_wins grid_harms")
    for label, rows in counts.items():
        print(*label, *np.sum(rows, axis=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument(
        "--limit",
        type=int,
        choices=range(1, 19),
        default=18,
        help="Maximum number of complete policy and key pairs in schedule order",
    )
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not args.summary_only:
        run(args.path, args.limit)
    summarize(args.path)
