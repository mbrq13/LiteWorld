"""Paired, scenario-level analysis after the frozen two-probe evaluation."""

from collections import defaultdict

import numpy as np

from .film import load_data
from .screen import BASES, FIELDS, OUT, table, write
from .stats import _intervals, harm_upper
from .study import SEEDS, model, read

PRIMARY = "static-conservative"


def outcomes(a, b, choices):
    """Unroll the logged policy as a lookup on exact simulator continuations."""
    u, v, j = np.asarray(choices, dtype=int).T
    ix = np.arange(len(u))
    for field in ("key", "kind", "c"):
        np.testing.assert_array_equal(a[field], b[field][j])
    np.testing.assert_array_equal(u, b["roll"][j])
    assert not u[a["early"]].any() and not v[b["early"][j]].any()
    m0 = a["full"][:, 0]
    m1 = a["full"][ix, u]
    m2 = b["full"][j, v]
    np.testing.assert_array_equal(m1, b["full"][j, 0])
    data = {k: a[k] for k in ("key", "c", "kind")}
    for col, k in enumerate(FIELDS):
        data[k] = m2[:, col]
        data["d" + k] = m2[:, col] - m0[:, col]
    data.update(
        first=u,
        second=v,
        row=j,
        first_success=m1[:, 0],
        second_effect=m2[:, 0] - m1[:, 0],
        first_effect=m1[:, 0] - m0[:, 0],
        saved=m2[:, 0] > m0[:, 0],
        lost=m2[:, 0] < m0[:, 0],
        recovered_from_fall=(m0[:, 1] == 0) & (m2[:, 0] == 1),
        any_action=(u != 0) | (v != 0),
    )
    for t, src, indices, act in [(1, a, ix, u), (2, b, j, v)]:
        y = src["full"][indices, :, 4]
        gain = y[np.arange(len(act)), act] - y[:, 0]
        best = y.max(1) - y[:, 0]
        valid = ~src["early"][indices]
        take = valid & (act != 0)
        data.update(
            {
                k + str(t): z
                for k, z in dict(
                    eligible=valid,
                    active=take,
                    false=take & (gain <= 0),
                    benefit=valid & (best > 0),
                    missed=valid & (best > 0) & (gain <= 0),
                    gain=gain,
                    regret=np.where(valid, best - gain, 0),
                    opportunity=np.where(valid, best, 0),
                ).items()
            }
        )
    np.testing.assert_allclose(data["gain1"] + data["gain2"], data["dreturn"], atol=1e-12)
    return data


def stack(rows):
    return {k: np.concatenate([d[k] for d in rows]) for k in rows[0]}


def restrict(d, mask):
    return {k: v[mask] for k, v in d.items()}


def ratio(a, b):
    return float(a / b) if b else None


def basic(d):
    keys = [
        "success",
        "survival",
        "return",
        "error",
        "tilt",
        "energy",
        "dsuccess",
        "dreturn",
        "dsurvival",
        "denergy",
        "derror",
        "saved",
        "lost",
        "any_action",
        "recovered_from_fall",
        "first_effect",
        "second_effect",
    ]
    result = {k: float(d[k].mean()) for k in keys}
    live = d["survival"] > 0
    result.update(
        survivor_error=ratio(d["error"][live].sum(), live.sum()),
        conditional_success=ratio(d["success"][d["eligible1"]].sum(), d["eligible1"].sum()),
        trials=len(live),
        keys=len(np.unique(d["key"])),
    )

    def total(k):
        return sum(int(d[k + t].sum()) for t in ("1", "2"))

    result.update(
        active=total("active"),
        eligible=total("eligible"),
        intervention_rate=ratio(total("active"), total("eligible")),
        false_rate=ratio(total("false"), total("active")),
        missed_rate=ratio(total("missed"), total("benefit")),
        regret=ratio(d["regret1"].sum() + d["regret2"].sum(), total("eligible")),
    )
    return result


def compare(d):
    fields = ["dsuccess", "dsurvival", "dreturn", "derror", "denergy", "dtilt"]
    values = np.column_stack([d[k] for k in fields])
    return dict(zip(fields, _intervals(values, d["key"], d["kind"])))


def verdict(id_rows, shams):
    diff = compare(id_rows)["dsuccess"]
    per = [float(id_rows["dsuccess"][id_rows["c"] == c].mean()) for c in (0, 1)]
    n = len(np.unique(shams["key"]))
    harms = len(np.unique(shams["key"][shams["lost"]]))
    upper = harm_upper(harms, n)
    err = compare(shams)["derror"]
    checks = dict(
        magnitude=diff["mean"] >= 0.05,
        sign=diff["lo"] > 0,
        both_nonnegative=min(per) >= 0,
        nominal_success=upper <= 0.02,
        nominal_error=err["upper95"] <= 0.03,
    )
    return dict(
        passed=all(checks.values()),
        checks=checks,
        success=diff,
        controller_gain=per,
        sham_keys=n,
        harms=harms,
        harm_upper=upper,
        sham_error=err,
        largest_sham_error_increase=float(shams["derror"].max()),
    )


def shift(d, b, arm, seed):
    m = model(arm, seed)
    x = b["x"][d["row"]]
    outside = np.abs((x - m.mu.numpy()) / m.sd.numpy()) > 6
    return outside.mean(axis=(1, 2))


def allocation(a, d):
    """Within-policy frequency control on matched first-decision histories."""
    y = a["full"][:, :, 4]
    expected = 0
    for c in (0, 1):
        valid = d["eligible1"] & (d["c"] == c)
        p = np.bincount(d["first"][valid], minlength=y.shape[1]) / max(1, valid.sum())
        mask = (a["c"] == c) & ~a["early"]
        expected += float((y[mask] - y[mask, :1]).sum(0) @ p / len(y))
    return expected


def analyze():
    summary, individual, family, probe, intervals, comparisons = [], [], [], [], {}, []
    primary = {}
    deploy = read(OUT / "deployment.json")
    for split in ("id", "ood", "sham"):
        a, b = load_data(split + "1"), load_data(split + "2")
        choices = read(OUT / (split + "_choices.json"))
        groups = defaultdict(list)
        for label, picks in choices.items():
            name, _, seed = label.partition("_")
            d = outcomes(a, b, picks)
            groups[name].append(d)
            individual.append(dict(split=split, method=name, seed=seed, **basic(d)))
            if name in ("static", "aggregate", "static-conservative", "aggregate-conservative"):
                arm = name.split("-")[0]
                clip = shift(d, b, arm, int(seed))
                for act in np.unique(d["first"]):
                    mask = d["first"] == act
                    sub = restrict(d, mask)
                    probe.append(
                        dict(
                            split=split,
                            method=name,
                            seed=seed,
                            prior=deploy["actions"][act],
                            count=int(mask.sum()),
                            active2=int(sub["active2"].sum()),
                            eligible2=int(sub["eligible2"].sum()),
                            clipped=float(clip[mask].mean()),
                            saves2=int((sub["second_effect"] > 0).sum()),
                            harms2=int((sub["second_effect"] < 0).sum()),
                            gain2=sub["gain2"].mean(),
                            regret2=sub["regret2"].mean(),
                        )
                    )
        intervals[split] = {}
        sets = {}
        for name, rows in groups.items():
            assert len(rows) == (1 if name in ("frozen", "heuristic", "oracle") else len(SEEDS))
            d = sets[name] = stack(rows)
            if name == PRIMARY:
                primary[split] = d
            intervals[split][name] = {}
            for c, base in [(None, "both"), *enumerate(BASES)]:
                s = d if c is None else restrict(d, d["c"] == c)
                ci = compare(s)
                intervals[split][name][base] = ci
                summary.append(
                    dict(
                        split=split,
                        method=name,
                        controller=base,
                        **basic(s),
                        success_lo=ci["dsuccess"]["lo"],
                        success_hi=ci["dsuccess"]["hi"],
                        realized_gain1=s["gain1"].mean(),
                        allocation_control=allocation(a, d) if c is None else None,
                    )
                )
                for k in np.unique(s["kind"]):
                    family.append(
                        dict(
                            split=split,
                            method=name,
                            controller=base,
                            kind=k,
                            **basic(restrict(s, s["kind"] == k)),
                        )
                    )
        for one, zero in [
            ("aggregate", "static"),
            ("aggregate-conservative", PRIMARY),
            (PRIMARY, "static"),
            ("direct1", "direct0"),
            ("standard1", "standard0"),
            ("direct1", "standard1"),
            ("direct0", "standard0"),
        ]:
            x, y = sets[one], sets[zero]
            np.testing.assert_array_equal(x["key"], y["key"])
            np.testing.assert_array_equal(x["c"], y["c"])
            m = {k: x[k] - y[k] if k.startswith("d") else x[k] for k in x}
            for metric, ci in compare(m).items():
                comparisons.append(
                    dict(split=split, method=one, reference=zero, metric=metric, **ci)
                )
    table(OUT / "summary.csv", summary)
    table(OUT / "seed.csv", individual)
    table(OUT / "families.csv", family)
    table(OUT / "shift.csv", probe)
    table(OUT / "contrasts.csv", comparisons)
    write(OUT / "intervals.json", intervals)
    write(OUT / "decision.json", verdict(primary["id"], primary["sham"]))


if __name__ == "__main__":
    analyze()
