"""Paired scenario inference and the validation-only authority gate. See docs/cc/STATS.md."""

import math

import numpy as np

_REPLICATES = 10_000
_SEED = 9401

# Pinned to the validation manifest. A contract test checks this against screen
# without requiring the simulator or ML stack to analyze a saved array table.
_VALIDATION = 48
_BASES = ("cts", "moe")
_KINDS = ("impulse", "force", "friction", "payload", "actuator", "support")
_LIBRARIES = {
    "command": ("stop", "accelerate", "left", "right"),
    "joint": ("extend", "crouch", "hips_left", "hips_right"),
    "feedback": ("catch", "level", "brace"),
    "switch": ("switch",),
}
_ACTIONS = ("noop", *(action for family in _LIBRARIES.values() for action in family))
_FIELDS = ("success", "survival", "error", "energy", "return", "fall", "onset", "tilt")
_METRICS = ("success", "survival", "error", "energy", "utility", "tilt")
_SUCCESS, _SURVIVAL, _UTILITY = map(_METRICS.index, ("success", "survival", "utility"))


def _resamples(sizes):
    """Count draws in blocks instead of materializing [replicate, key, contrast]."""
    rng = np.random.default_rng(_SEED)
    for index, n in enumerate(sizes):
        block = max(1, 65536 // n)
        for start in range(0, _REPLICATES, block):
            size = min(block, _REPLICATES - start)
            draws = rng.integers(n, size=(size, n))
            draws += n * np.arange(size)[:, None]
            weights = np.bincount(draws.ravel(), minlength=draws.size).reshape(draws.shape)
            yield index, slice(start, start + size), weights.astype(np.min_scalar_type(n))


def _intervals(delta, keys, kinds, resamples=None):
    """Bootstrap aligned contrasts together. One row of the sampling frame per key."""
    _, first, inverse, count = np.unique(
        keys, return_index=True, return_inverse=True, return_counts=True
    )
    labels = kinds[first]
    if not np.array_equal(labels[inverse], kinds):
        raise ValueError("Each scenario key must belong to just one family")
    frame = np.zeros((len(first), delta.shape[1]))
    np.add.at(frame, inverse, delta)
    frame /= count[:, None]

    families = [frame[labels == name] for name in np.unique(labels)]
    mean = np.mean([family.mean(0) for family in families], axis=0)
    samples = np.zeros((_REPLICATES, delta.shape[1]))
    if resamples is None:
        resamples = _resamples(map(len, families))
    for index, batch, weights in resamples:
        if index >= len(families):  # A single-family slice uses just the first stratum.
            break
        values = families[index]
        samples[batch] += (weights @ values) / len(values)
    samples /= len(families)
    bounds = np.percentile(samples, [2.5, 97.5, 95], axis=0)
    return [
        dict(mean=float(m), lo=float(lo), hi=float(hi), upper95=float(upper))
        for m, (lo, hi, upper) in zip(mean, bounds.T)
    ]


def paired(delta, keys, kinds):
    """Equal-family paired mean and percentile bounds, averaging repeats within key."""
    delta, keys, kinds = map(np.asarray, (delta, keys, kinds))
    if delta.ndim != 1 or not delta.size or delta.shape != keys.shape or keys.shape != kinds.shape:
        raise ValueError("Expected nonempty aligned vectors of gains, scenario keys and families")
    if delta.dtype.kind not in "iuf" or not np.isfinite(delta).all():
        raise ValueError("Expected finite numeric gains")
    if kinds.dtype.kind == "O" and all(isinstance(k, str) for k in kinds):
        kinds = kinds.astype(str)
    if keys.dtype.kind == "O" and (
        all(isinstance(k, str) for k in keys) or all(isinstance(k, (int, np.integer)) for k in keys)
    ):
        keys = np.asarray(keys.tolist())
    if keys.dtype.kind not in "iuU" or kinds.dtype.kind != "U" or (kinds == "").any():
        raise ValueError("Expected integer or string scenario keys and named families")
    return _intervals(delta[:, None], keys, kinds)[0]


def harm_upper(harmed, n):
    """Exact one-sided 95% Clopper-Pearson bound on the probability of any harm per key."""
    if not all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in (harmed, n)):
        raise ValueError("Expected integer counts")
    harmed, n = int(harmed), int(n)
    if not 0 <= harmed <= n or not n:
        raise ValueError("Expected 0 <= harmed <= n and n > 0")
    if harmed == n:
        return 1.0
    target = math.log(0.05)
    if harmed == 0:
        return -math.expm1(target / n)
    # Invert P_p[X <= harmed] = 0.05. Work in log space, including the binomial coefficients.
    k = np.arange(harmed + 1)
    log_choose = np.zeros(harmed + 1)
    log_choose[1:] = np.cumsum(np.log((n + 1 - k[1:]) / k[1:]))
    lo, hi = 0.0, 1.0
    for _ in range(64):
        p = (lo + hi) / 2
        if p == lo or p == hi:
            break
        terms = log_choose + k * math.log(p) + (n - k) * math.log1p(-p)
        if np.logaddexp.reduce(terms) > target:
            lo = p
        else:
            hi = p
    return hi


def _validation(d):
    """Check the complete locked split, then put it in (key, controller) order."""
    n = _VALIDATION * len(_KINDS) * len(_BASES)
    shape = (n, len(_ACTIONS), len(_FIELDS))
    shapes = {name: (n,) for name in ("key", "kind", "level", "c", "early", "steps")}
    shapes.update(x=(n, 10, 45), short=shape, full=shape)
    for name, expected in shapes.items():
        if name not in d or np.shape(d[name]) != expected:
            raise ValueError(f"Expected complete validation {name}{expected}")
        x = np.asarray(d[name])
        if name == "kind":
            if x.dtype.kind != "U":
                raise ValueError("Expected perturbation names")
        elif x.dtype.kind not in "biuf" or not np.isfinite(x).all():
            raise ValueError(f"Expected finite validation {name}")

    order = np.lexsort((d["c"], d["key"]))
    data = {name: np.asarray(d[name])[order] for name in shapes if name != "x"}
    keys, kinds, c = data["key"], data["kind"], data["c"]
    expected = 3_000_000 + np.arange(len(_KINDS))[:, None] * 10_000 + np.arange(_VALIDATION)
    expected = expected.ravel()
    if (
        keys.dtype.kind not in "iu"
        or c.dtype.kind not in "iu"
        or not np.array_equal(keys, np.repeat(expected, len(_BASES)))
        or not np.array_equal(c, np.tile(np.arange(len(_BASES)), len(expected)))
        or not np.array_equal(kinds, np.repeat(_KINDS, _VALIDATION * len(_BASES)))
    ):
        raise ValueError("Expected both controllers exactly once per scheduled validation key")
    for kind in _KINDS:
        levels = np.unique(data["level"][kinds == kind])
        if (
            len(levels) != 1
            or levels[0] <= 0
            or (kind in ("friction", "actuator") and levels[0] > 1)
        ):
            raise ValueError(f"Expected one valid level for {kind}")
    if (data["steps"] != 850 + len(_ACTIONS) * 1000).any():
        raise ValueError("Incomplete validation branch count")
    if not np.isin(data["early"], [0, 1]).all():
        raise ValueError("Expected binary early flags")
    data["early"] = data["early"].astype(bool)
    commands = np.asarray(d["x"])[order, :, 6:9]
    if not np.array_equal(commands[::2], commands[1::2]):
        raise ValueError("Controllers must share the scenario command")

    field = _FIELDS.index
    onset = data["full"][:, 0, field("onset")]
    if not np.isin(onset, range(75, 80)).all() or not np.array_equal(onset[::2], onset[1::2]):
        raise ValueError("Expected a shared perturbation onset per key")
    fall = data["full"][:, :, field("fall")]
    short_fall = data["short"][:, :, field("fall")]
    if (
        not np.isin(fall, range(-1, 185)).all()
        or not np.array_equal(short_fall, np.where(fall < 135, fall, -1))
        or (((fall >= 0) & (fall < 85)) != data["early"][:, None]).any()
        or (fall[data["early"]] != fall[data["early"], :1]).any()
    ):
        raise ValueError("Inconsistent first failure or early flag")
    columns = [field("return" if metric == "utility" else metric) for metric in _METRICS]
    for name in ("short", "full"):
        m = data[name]
        if (m[:, :, field("onset")] != onset[:, None]).any():
            raise ValueError("Branch onset mismatch")
        failure = m[:, :, field("fall")]
        success, survival = m[:, :, field("success")], m[:, :, field("survival")]
        if (
            not np.isin(success, [0, 1]).all()
            or (survival != (failure == -1)).any()
            or (success > survival).any()
        ):
            raise ValueError("Inconsistent success, survival or failure")
        data[name] = m[:, :, columns].astype(float)
    data["pre"] = (fall[:, 0] >= 0) & (fall[:, 0] < onset)
    return data


def _means(rows):
    return dict(zip(_METRICS, np.mean(rows, axis=0).tolist())) if len(rows) else None


def _rate(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _breakdown(d, summarize):
    """Each unconditional slice is balanced by design, including controller × kind cells."""
    controllers = {base: d["c"] == i for i, base in enumerate(_BASES)}
    kinds = {kind: d["kind"] == kind for kind in _KINDS}
    return dict(
        pooled=summarize(np.ones(len(d["c"]), dtype=bool)),
        by_controller={c: summarize(mask) for c, mask in controllers.items()},
        by_kind={k: summarize(mask) for k, mask in kinds.items()},
        cells={
            k: {c: summarize(km & cm) for c, cm in controllers.items()} for k, km in kinds.items()
        },
    )


def _frozen(d, mask):
    nominal = d["full"][:, 0]
    reachable = mask & ~d["early"]
    return dict(
        n=int(mask.sum()),
        reachable=int(reachable.sum()),
        before_onset=int(d["pre"][mask].sum()),
        early=int(d["early"][mask].sum()),
        after_decision=int((nominal[reachable, _SURVIVAL] == 0).sum()),
        mean=_means(nominal[mask]),
        conditional=_means(nominal[reachable]),
    )


def _ranking(short, full):
    """Only within-state comparisons. Keep one-sided ties separate from reversals."""
    i, j = np.triu_indices(full.shape[1], 1)
    a = np.sign(short[:, i] - short[:, j])
    b = np.sign(full[:, i] - full[:, j])
    concordant = int((a * b > 0).sum())
    reversed_pairs = int((a * b < 0).sum())
    short_only = int(((a == 0) & (b != 0)).sum())
    full_only = int(((a != 0) & (b == 0)).sum())
    comparable = concordant + reversed_pairs
    scale = math.sqrt((comparable + short_only) * (comparable + full_only))
    changed = int((short.argmax(1) != full.argmax(1)).sum())
    return dict(
        n=len(full),
        winner_changed=changed,
        winner_changed_rate=_rate(changed, len(full)),
        short_top_ties=int(((short == short.max(1, keepdims=True)).sum(1) > 1).sum()),
        full_top_ties=int(((full == full.max(1, keepdims=True)).sum(1) > 1).sum()),
        concordant=concordant,
        reversed=reversed_pairs,
        tied_short_only=short_only,
        tied_full_only=full_only,
        tied_both=int(((a == 0) & (b == 0)).sum()),
        strict_agreement=_rate(concordant, comparable),
        tau_b=_rate(concordant - reversed_pairs, scale),
    )


def _controls(d, actions, choice):
    """In-sample fixed and state-independent frequency controls, always abstaining early."""
    delta = d["full"][:, actions] - d["full"][:, :1]
    delta[d["early"]] = 0
    by_controller = {}
    best, mix = [], []
    for i, base in enumerate(_BASES):
        mask = d["c"] == i
        means = delta[mask].mean(0)
        winner = int(means[:, _UTILITY].argmax())
        counts = np.bincount(choice[mask & ~d["early"]], minlength=len(actions))
        # The early rows already contribute zero to each fixed-action mean.
        matched = (counts @ means) / max(1, counts.sum())
        best.append(means[winner])
        mix.append(matched)
        by_controller[base] = dict(
            best_action=actions[winner],
            fixed_gain={_ACTIONS[a]: _means(delta[mask, j]) for j, a in enumerate(actions)},
            frequency_matched_gain=dict(zip(_METRICS, matched.tolist())),
        )
    means = delta.mean(0)
    return dict(
        best_action=actions[int(means[:, _UTILITY].argmax())],
        fixed_gain={_ACTIONS[a]: _means(delta[:, j]) for j, a in enumerate(actions)},
        by_controller=by_controller,
        best_per_controller_gain=_means(best),
        frequency_matched_gain=_means(mix),
    )


def _library(d, actions, resamples):
    short, full = (d[name][:, actions, _UTILITY] for name in ("short", "full"))
    early = d["early"]
    # Local column 0 is always nominal. First maximum breaks ties in bank order.
    choice = np.where(early, 0, full.argmax(1))
    proxy = np.where(early, 0, short.argmax(1))
    rows = np.arange(len(choice))
    selected = d["full"][rows, np.asarray(actions)[choice]]
    delta = selected - d["full"][:, 0]
    regret = full[rows, choice] - full[rows, proxy]
    proxy_gain = full[rows, proxy] - full[:, 0]
    short_gain = short[rows, proxy] - short[:, 0]
    contrasts = np.column_stack((delta, regret, proxy_gain, short_gain))

    def summarize(mask):
        reachable = mask & ~early
        n = int(reachable.sum())
        intervals = _intervals(contrasts[mask], d["key"][mask], d["kind"][mask], resamples)
        regret_ci, proxy_ci, short_ci = intervals[len(_METRICS) :]
        interventions = int((choice[reachable] != 0).sum())
        suboptimal = int((regret[reachable] > 0).sum())
        return dict(
            n=int(mask.sum()),
            reachable=n,
            mean=_means(selected[mask]),
            gain=dict(zip(_METRICS, intervals)),
            conditional=_means(selected[reachable]),
            conditional_gain=_means(delta[reachable]),
            saved=int((delta[mask, _SUCCESS] > 0).sum()),
            lost=int((delta[mask, _SUCCESS] < 0).sum()),
            interventions=interventions,
            intervention_rate=_rate(interventions, n),
            action_counts=np.bincount(choice[reachable], minlength=len(actions)).tolist(),
            horizon=dict(
                ranking=_ranking(short[reachable], full[reachable]),
                short_gain=short_ci,
                full_gain_of_short_choice=proxy_ci,
                regret=regret_ci,
                conditional_regret=_rate(regret[reachable].sum(), n),
                suboptimal=suboptimal,
                suboptimal_rate=_rate(suboptimal, n),
            ),
        )

    report = _breakdown(d, summarize)
    report.update(actions=actions, controls=_controls(d, actions, choice))
    return report, delta[:, _SUCCESS] > 0


def authority(d):
    """Evaluate the four first-probe libraries on complete screen.collect validation rows."""
    d = _validation(d)
    frozen = _breakdown(d, lambda mask: _frozen(d, mask))
    in_band = [k for k, row in frozen["by_kind"].items() if 0.2 <= row["mean"]["success"] <= 0.8]
    early = float(d["early"].mean())
    discrimination = dict(passed=len(in_band) >= 2 and early <= 0.1, in_band=in_band, early=early)

    # Every validation slice has 48 independent keys per included family.
    resamples = list(_resamples([_VALIDATION] * len(_KINDS)))
    libraries, saved = {}, {}
    for name, candidates in _LIBRARIES.items():
        actions = [0] + [_ACTIONS.index(a) for a in candidates]
        report, saved[name] = _library(d, actions, resamples)
        gain = report["pooled"]["gain"]
        report["passed"] = gain["success"]["mean"] >= 0.05 and gain["utility"]["lo"] > 0
        libraries[name] = report
    qualifying = [name for name, lib in libraries.items() if lib["passed"]]
    passed = discrimination["passed"] and bool(qualifying)
    bank = [0]
    if passed:
        bank.extend(a for name in qualifying for a in libraries[name]["actions"][1:])
    overlap = {a: {b: int((x & y).sum()) for b, y in saved.items()} for a, x in saved.items()}
    return dict(
        passed=passed,
        bank=bank,
        qualifying=qualifying,
        actions=list(_ACTIONS),
        keys=len(np.unique(d["key"])),
        levels={k: float(d["level"][d["kind"] == k][0]) for k in _KINDS},
        bootstrap=dict(replicates=_REPLICATES, seed=_SEED),
        discrimination=discrimination,
        frozen=frozen,
        libraries=libraries,
        overlap=overlap,
        saved_by_any=int(np.logical_or.reduce(list(saved.values())).sum()),
        union=_library(d, bank, resamples)[0] if passed and len(qualifying) > 1 else None,
    )
