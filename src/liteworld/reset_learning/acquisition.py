"""Adaptive state acquisition with disclosed query and physical-step costs."""

from dataclasses import dataclass

import numpy as np

STRATEGIES = ("uniform", "failure", "diverse", "sgs", "progress", "sensitivity")


def features(history):
    x = np.asarray(history, dtype=np.float64)
    current = x[..., -1, :]
    change = x[..., -4:, :].mean(axis=-2) - x[..., :4, :].mean(axis=-2)
    return np.concatenate((current, change), axis=-1)


def paired_targets(rows):
    out = np.array([[b["success"] for b in row["outcomes"]] for row in rows])
    return out[:, 1:3], out[:, 2:]


@dataclass
class Purchase:
    selected: np.ndarray
    histories: np.ndarray
    release: np.ndarray
    continue_: np.ndarray
    eligible: np.ndarray
    steps: int
    probabilities: np.ndarray
    costs: np.ndarray


def matched_cap(batches, tail_cap):
    """Retain chronological purchases up to a common physical-step cap."""
    steps = 0
    kept = []
    for batch in batches:
        if steps + batch.steps > tail_cap:
            count = int(np.searchsorted(np.cumsum(batch.costs), tail_cap - steps, side="right"))
            if count:
                n = 2 * count
                kept.append(
                    Purchase(
                        batch.selected[:count],
                        batch.histories[:n],
                        batch.release[:n],
                        batch.continue_[:n],
                        batch.eligible[:n],
                        int(batch.costs[:count].sum()),
                        batch.probabilities[:count],
                        batch.costs[:count],
                    )
                )
            break
        kept.append(batch)
        steps += batch.steps
    return kept


class ReplayPool:
    """Expose causal prefixes and query labels by physical scenario."""

    def __init__(self, rows):
        ordered = sorted(rows, key=lambda r: (r["key"], r["policy"]))
        self.keys = np.array(sorted({r["key"] for r in ordered}))
        if len(ordered) != len(self.keys) * 2:
            raise ValueError("Both policies are required at each scenario")
        if any(
            [r["policy"] for r in ordered[i : i + 2]] != ["cts", "moe"]
            or ordered[i]["key"] != ordered[i + 1]["key"]
            for i in range(0, len(ordered), 2)
        ):
            raise ValueError("Missing matched policy rows")
        self.history = np.asarray([r["history"][1:] for r in ordered], dtype=np.float32)
        self.eligible = np.asarray([r["eligible"][1:] for r in ordered], dtype=bool)
        self._rows = ordered
        # Compulsory active prefix reaches the second release point for every state.
        self.prefix_steps = sum(10 * (r["scenario"]["start"] + 30) for r in ordered)
        self.available = np.ones(len(self.keys), dtype=bool)

    def purchase(self, chosen, probability):
        if not self.available[chosen].all() or len(set(chosen)) != len(chosen):
            raise ValueError("A physical scenario can only be queried once")
        self.available[chosen] = False
        indices = (2 * chosen[:, None] + np.arange(2)).ravel()
        rows = [self._rows[i] for i in indices]
        release, cont = paired_targets(rows)
        # Attribute all remaining branch work including no-op. A live service
        # would perform this work only for the selected scenarios.
        costs = (
            np.array([r["physical_steps"] - 10 * (r["scenario"]["start"] + 30) for r in rows])
            .reshape(-1, 2)
            .sum(1)
        )
        return Purchase(
            chosen,
            self.history[indices],
            release,
            cont,
            self.eligible[indices],
            int(costs.sum()),
            np.array(probability),
            costs,
        )


def fit_ridge(x, y, rng, regularization=36):
    ix = rng.integers(len(x), size=len(x))
    xx, yy = x[ix], y[ix]
    return np.linalg.solve(xx.T @ xx + regularization * np.eye(x.shape[-1]), xx.T @ yy)


def scores(strategy, design, purchased, rng, previous):
    n = len(design)
    known = np.concatenate([p.selected for p in purchased])
    if strategy == "uniform":
        return np.ones(n), None
    if strategy == "diverse":
        signatures = design.mean(axis=1)
        difference = signatures[:, None] - signatures[known][None, :]
        return (difference**2).mean(-1).min(1) ** 0.5, None

    x = np.concatenate([design[p.selected] for p in purchased]).reshape(-1, design.shape[-1])
    y = np.concatenate([np.stack((p.release, p.continue_), axis=-1) for p in purchased]).reshape(
        -1, 2
    )
    eligible = np.concatenate([p.eligible for p in purchased]).ravel()
    if not eligible.any():
        return np.ones(n), None
    predictions = np.array([design @ fit_ridge(x[eligible], y[eligible], rng) for _ in range(5)])
    predictions = np.clip(predictions, 0, 1)
    release = predictions[..., 0].mean(0)
    if strategy == "failure":
        return (1 - release).mean(1), None
    if strategy == "sgs":
        return (4 * release * (1 - release)).mean(1), None
    if strategy == "progress":
        w = np.ones(n) if previous is None else np.abs(release - previous).mean(1)
        return w, release
    difference = predictions[..., 1] - predictions[..., 0]
    return (4 * release * (1 - release) + 2 * difference.mean(0) ** 2 + difference.std(0)).mean(
        1
    ), None


def acquire(pool, strategy, seed, budget, batch=8):
    """Return nested query batches. Record true conditional sampling probabilities."""
    if strategy not in STRATEGIES or not 1 <= batch <= budget <= len(pool.keys):
        raise ValueError("Invalid acquisition configuration")
    rng = np.random.default_rng(seed)
    x = features(pool.history).reshape(len(pool.keys), 4, -1)
    center, spread = x.mean((0, 1)), x.std((0, 1))
    design = np.clip((x - center) / np.maximum(spread, 0.03), -6, 6)
    design = np.concatenate((design, np.ones((*design.shape[:2], 1))), axis=-1)
    acquired = []
    previous = None
    while sum(len(p.selected) for p in acquired) < budget:
        score = np.ones(len(x))
        if acquired:
            score, previous = scores(strategy, design, acquired, rng, previous)
        labels, prob = [], []
        candidates = np.flatnonzero(pool.available)
        chosen_size = min(batch, budget - sum(len(p.selected) for p in acquired))
        for _ in range(chosen_size):
            normalized = score[candidates]
            total = normalized.sum()
            base = np.ones(len(candidates)) / len(candidates)
            p = 0.25 * base + 0.75 * normalized / total if total > 0 else base
            selected = rng.choice(len(candidates), p=p)
            labels.append(candidates[selected])
            prob.append(p[selected])
            candidates = np.delete(candidates, selected)
        acquired.append(pool.purchase(np.asarray(labels), prob))
    return acquired
