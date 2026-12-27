"""CPU-only matched scenario analysis. See docs/cda/protocol.md for the estimand."""

import numpy as np

from liteworld.cc.stats import harm_upper, paired

SEEDS = (11, 29, 47)


def _panel(manifest, controllers, seeds, rows, width):
    """Index the full product of scheduled keys, controllers and three training seeds."""
    keys, controllers, seeds = tuple(sorted(manifest)), tuple(controllers), tuple(seeds)
    if not keys or not controllers or len(set(controllers)) != len(controllers):
        raise ValueError("Expected a nonempty schedule and distinct controllers")
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Expected three distinct training seeds")
    kinds = [manifest[k] for k in keys]
    if not all(isinstance(label, str) and label for label in (*kinds, *controllers)):
        raise ValueError("Expected named families and controllers")
    indices = [{x: i for i, x in enumerate(axis)} for axis in (keys, controllers, seeds)]
    values = np.full((len(keys), len(controllers), len(seeds), width), np.nan)
    for key, controller, seed, *scores in rows:
        try:
            index = indices[0][key], indices[1][controller], indices[2][seed]
        except KeyError as exc:
            raise ValueError("Observation outside the locked schedule") from exc
        if not np.isnan(values[index][0]):
            raise ValueError("Duplicate key, controller and seed")
        arr = np.asarray(scores)
        if arr.shape != (width,) or arr.dtype.kind not in "biuf" or not np.isfinite(arr).all():
            raise ValueError(f"Expected {width} finite numeric scores")
        values[index] = arr
    if not np.isfinite(values).all():
        raise ValueError("Incomplete panel")
    return np.asarray(keys), np.asarray(kinds), controllers, seeds, values


def _summary(delta, keys, kinds, seeds):
    """One delta per key and fit. Intervals condition on these three fixed fits."""
    by_family = np.array([delta[kinds == f].mean(axis=0) for f in np.unique(kinds)])
    effects = by_family.mean(axis=0)
    return {
        **paired(delta.mean(axis=1), keys, kinds),
        "by_seed": {str(s): float(x) for s, x in zip(seeds, effects)},
        "seed_sd": float(effects.std(ddof=1)),
        "leave_one_out": {str(s): float(np.delete(effects, i).mean()) for i, s in enumerate(seeds)},
    }


def paired_effect(manifest, controllers, rows, seeds=SEEDS):
    """Analyze (key, controller, seed, candidate, reference) rows for a scalar endpoint.

    Supply a locked {key: family} mapping and one paired row per scheduled cell.
    Repeat a deterministic comparator on the same keys for each seed.

    >>> schedule = {1: "force", 2: "force", 3: "impulse"}
    >>> rows = [(k, "a", s, k == 3 and s == 11, 0) for k in schedule for s in SEEDS]
    >>> result = paired_effect(schedule, ["a"], rows)
    >>> result["pooled"]["mean"] == 1 / 6  # equal families, then equal fits
    True
    >>> result["pooled"]["leave_one_out"]["11"]
    0.0
    >>> paired_effect(schedule, ["a"], rows[:-1])
    Traceback (most recent call last):
    ...
    ValueError: Incomplete panel
    """
    keys, kinds, controllers, seeds, panel = _panel(manifest, controllers, seeds, rows, 2)
    delta = panel[..., 0] - panel[..., 1]
    return {
        "keys": len(keys),
        "pooled": _summary(delta.mean(axis=1), keys, kinds, seeds),
        "by_controller": {
            c: _summary(delta[:, i], keys, kinds, seeds) for i, c in enumerate(controllers)
        },
    }


def nominal(manifest, controllers, rows, seeds=SEEDS):
    """Analyze IID sham keys across all controllers and seeds against a deterministic base.

    Rows have (key, controller, seed, candidate success, base success,
    candidate error in m/s, base error in m/s). Each key contributes at most one harm.

    >>> schedule = dict.fromkeys(range(320), "sham")
    >>> rows = [(k, "a", s, k >= 2, 1, .1, .1) for k in schedule for s in SEEDS]
    >>> result = nominal(schedule, ["a"], rows)
    >>> result["harms"], result["passed"]
    (2, True)
    """
    keys, kinds, controllers, _, panel = _panel(manifest, controllers, seeds, rows, 4)
    if len(np.unique(kinds)) != 1:
        raise ValueError("Exact binomial bound requires a single IID nominal schedule")
    if not np.isin(panel[..., :2], (0, 1)).all() or (panel[..., 2:] < 0).any():
        raise ValueError("Expected binary success and nonnegative errors")
    if (panel[..., 1::2] != panel[:, :, :1, 1::2]).any():
        raise ValueError("Frozen nominal outcome differs between fits")
    harms = int((panel[..., 0] < panel[..., 1]).any(axis=(1, 2)).sum())
    upper = harm_upper(harms, len(keys))
    error = (panel[..., 2] - panel[..., 3]).mean(axis=2)
    pooled = paired(error.mean(axis=1), keys, kinds)
    individual = {c: paired(error[:, i], keys, kinds) for i, c in enumerate(controllers)}
    return {
        "keys": len(keys),
        "harms": harms,
        "harm_upper": upper,
        "error": pooled,
        "error_by_controller": individual,
        "passed": upper <= 0.02 and pooled["upper95"] <= 0.03,
    }
