"""Controller estimates conditional on each fixed policy, paired at scene seed."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from liteworld.cf.stats import interval
from liteworld.skills.physical import DATA, OUT, table
from liteworld.skills.run import KINDS, jobs

METRICS = (
    "success",
    "fall",
    "collision",
    "body",
    "limb",
    "low",
    "tip",
    "persistent",
    "sustained",
    "effective_m",
    "tracking",
    "before",
    "during",
    "after",
    "work",
    "sat",
    "slew",
    "active",
    "switches",
    "p50",
    "p95",
    "time_capped",
    "barrier_full",
)


def read(name):
    with (OUT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def evaluate(transfer=False):
    rows = []
    hashes = defaultdict(set)
    for stage in ["transfer"] if transfer else ["baseline", "skills"]:
        data = read(stage)
        assert len(data) == len(jobs(stage))
        for r, job in zip(data, jobs(stage)):
            assert (r["robot"], int(r["seed"]), r["kind"], r["method"], int(r["fit"])) == job
            hashes[r["seed"], r["kind"]].add(r["pair"])
            if int(r["fall"]) or int(r["collision"]):
                assert float(r["effective_m"]) == int(r["success"]) == 0
            if int(r["invalid"]):
                assert int(r["fall"]) and int(r["steps"]) < int(r["invalid"])
            rows.append(r)
    assert all(len(v) == 1 for v in hashes.values())
    main = []
    paired = []
    seeds = sorted({x["seed"] for x in rows})
    methods = sorted({x["method"] for x in rows})
    for family in ["all", *KINDS]:
        estimates = {}
        for m in methods:
            g = [r for r in rows if r["method"] == m and family in ("all", r["kind"])]
            fits = sorted({r["fit"] for r in g})
            group = defaultdict(list)
            for r in g:
                group[r["fit"], r["seed"]].append([float(r[a]) for a in METRICS])
            a = np.array([[np.mean(group[f, s], axis=0) for s in seeds] for f in fits])
            estimates[m] = a.mean(0)
            durations = [float(r["duration"]) for r in g if r["duration"]]
            main.append(
                dict(
                    kind=family,
                    method=m,
                    n=len(g),
                    **dict(zip(METRICS, a.mean((0, 1)))),
                    **{
                        key + "_fit_sd": float(a[:, :, i].mean(1).std(ddof=1))
                        if len(fits) > 1
                        else None
                        for i, key in enumerate(METRICS[:4])
                    },
                    invalid=sum(int(r["invalid"]) > 0 for r in g),
                    challenged=sum(int(r["challenged"]) for r in g),
                    recovered=len(durations),
                    duration=np.mean(durations) if durations else None,
                )
            )
        for m, b in estimates.items():
            if m == "viable":
                continue
            # The switch ablations and V3/V4 have one fixed seed. Compare the same fit.
            if not transfer and m in ["height", "physical", "risk", "V3", "V4"]:
                a = np.array(
                    [
                        np.mean(
                            [
                                [float(r[key]) for key in METRICS]
                                for r in rows
                                if r["seed"] == s
                                and r["method"] == "viable"
                                and r["fit"] == "131"
                                and family in ("all", r["kind"])
                            ],
                            axis=0,
                        )
                        for s in seeds
                    ]
                )
            else:
                a = estimates["viable"]
            for i, key in enumerate(METRICS):
                paired.append(
                    dict(
                        kind=family,
                        other=m,
                        metric=key,
                        active=a[:, i].mean(),
                        baseline=b[:, i].mean(),
                        **interval(a[:, i] - b[:, i]),
                    )
                )
    return main, paired


def perturb():
    rows = read("baseline") + read("skills")
    groups = defaultdict(list)
    for r in rows:
        if r["kind"] == "id":
            continue
        groups[r["method"], int(float(r["force"]))].append(r)
    out = []
    for (m, f), g in sorted(groups.items()):
        out.append(
            dict(
                method=m,
                force=f,
                n=len(g),
                challenged=sum(int(r["challenged"]) for r in g),
                recovered=sum(int(r["recovered"]) for r in g),
                **{
                    key: np.mean([float(r[key]) for r in g])
                    for key in ["success", "fall", "sustained", "effective_m"]
                },
            )
        )
    return out


def timing():
    """Retrospective timing. Courses already lost before a push cannot be saved by responding to it."""
    from .pool import scenario

    groups = defaultdict(list)
    for r in read("baseline") + read("skills"):
        if r["kind"] != "id":
            groups[r["method"]].append(r)
    rows = []
    for m, group in sorted(groups.items()):
        for kind in ("all", "support", "traction", "mixed"):
            g = [r for r in group if kind in ("all", r["kind"])]
            falls = [r for r in g if int(r["fall"])]
            early = [
                r for r in falls if int(r["steps"]) <= scenario(int(r["seed"]), r["kind"]).impact
            ]
            rows.append(
                dict(
                    method=m,
                    kind=kind,
                    n=len(g),
                    falls=len(falls),
                    before_push=len(early),
                    post_push=len(falls) - len(early),
                    early_then_regain=sum(int(r["recovered"]) for r in early),
                    early_then_finish_stable=sum(int(r["sustained"]) for r in early),
                )
            )
    return rows


def external():
    out = []
    for m in ["base", "skill"]:
        rows = read("gauge_" + m)
        assert len(rows) == 18
        for robot in ["go2", "go2_moe"]:
            for kind in ["all", "stairs_fd", "wave", "obstacle"]:
                g = [r for r in rows if r["robot"] == robot and kind in ("all", r["kind"])]
                out.append(
                    dict(
                        robot=robot,
                        kind=kind,
                        method=m,
                        n=len(g),
                        warnings=sum(r["warning"] != "None" for r in g),
                        errors=sum(r["error"] != "None" for r in g),
                        calls=sum(int(r["calls"]) for r in g),
                        modified=sum(int(r["modified"]) for r in g),
                        **{
                            key: np.mean([float(r[key]) for r in g])
                            for key in sorted(set(rows[0]) - set(list(rows[0])[:11]))
                        },
                    )
                )
    return out


def outputs():
    a, b = evaluate()
    c, d = evaluate(True)
    impulses, paired_impulses = impulse_stats()
    shifts, effects = alignment_stats()
    return dict(
        impulse_summary=impulses,
        impulse_paired=paired_impulses,
        shift=shifts,
        option_effects=effects,
        summary=a,
        paired=b,
        transfer_summary=c,
        transfer_paired=d,
        perturb=perturb(),
        timing=timing(),
        external=external(),
    )


def report():
    for key, rows in outputs().items():
        table(OUT / (key + ".csv"), rows)
    from liteworld.skills.plots import plots

    plots()


def verify():
    for key, rows in outputs().items():
        prev = read(key)
        assert len(rows) == len(prev)
        for a, b in zip(rows, prev):
            for k, v in a.items():
                if v is None or isinstance(v, str):
                    assert (v or "") == b[k]
                else:
                    assert abs(float(b[k]) - v) < 1e-8
    audit = read("audit")
    assert len(audit) == 123 and sum(int(x["prior"]) for x in audit) == 67
    assert len(read("predict")) == 18
    for lead in (1, 6, 10):
        rows = [r for r in read("pulse") if int(r["lead"]) == lead]
        assert len(rows) == 24 * 19
        assert len({r["seed"] for r in rows if int(r["saved"])}) == {1: 0, 6: 3, 10: 5}[lead]
    from .pool import BANK

    retained = {
        r["seed"]
        for r in read("pulse")
        if int(r["lead"]) == 10 and int(r["saved"]) and int(r["a"]) in BANK
    }
    assert len(retained) == 4
    for n in ("32", "160"):
        arms = [r for r in read("curricula") if r["n"] == n]
        assert (
            len(arms) == 3 and len({(r["steps"], r["updates"], r["selected"]) for r in arms}) == 1
        )
        for r in arms:
            items = read(f"starts_{r['arm']}_{n}")
            assert len({(a["seed"], a["state"]) for a in items}) == len(items) == 3 * int(n)
            assert all(1020000 <= int(a["seed"]) < 1020000 + int(n) for a in items)
    assert len(read("full")) == len({r["seed"] for r in read("full")}) == 240
    for r in read("full"):
        path = DATA / (r["seed"] + ".npz")
        if path.exists():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"]
    for name in ("protocol", "impulse", "weights"):
        if name == "weights" and not (OUT / "weights.sha256").exists():
            continue
        for line in (OUT / (name + ".sha256")).read_text().splitlines():
            digest, path = line.split()
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
    for m in ["base", "skill"]:
        for r in read("gauge_" + m):
            path = (
                OUT
                / "gauge"
                / ("_".join(r[k] for k in ["robot", "method", "kind", "seed"]) + ".json")
            )
            obj = json.loads(path.read_text())
            for k, x in obj["official"]["target_pos_velocity"].items():
                assert abs(float(r[k]) - x["mean"]) < 1e-8
    print(
        "Verified matched controller records, intervals, transfer, recovery sources and official metrics."
    )


def alignment_stats():
    """Paired held-out outcomes for exactly the same first action and history."""
    from .pool import BANK, BASE, SIZES

    rows = read("alignment")
    assert len(rows) == SIZES[2] * 6 * len(BANK)
    for j in range(0, len(rows), len(BANK)):
        block = rows[j : j + len(BANK)]
        assert len({(x["seed"], x["tick"]) for x in block}) == 1
        assert [int(x["option"]) for x in block] == BANK
        assert int(block[0]["seed"]) == BASE[2] + j // (6 * len(BANK))
    assert len({(r["seed"], r["tick"]) for r in rows}) == 6 * SIZES[2]

    def mat(key):
        return np.array([float(r[key]) for r in rows]).reshape(-1, len(BANK))

    groups = defaultdict(list)
    for r in read("decisions"):
        groups[r["arm"], r["fit"]].append(r)
    assert len(groups) == 9
    out = []
    comparison = []
    sets = []
    for name, util, bad, saves in [
        (
            "guide",
            mat("teacher"),
            mat("teacher_bad").astype(bool),
            mat("teacher_save").astype(bool),
        ),
        ("Guard", mat("utility"), mat("bad").astype(bool), mat("save").astype(bool)),
    ]:
        ix = np.arange(len(util))
        oracle = util.argmax(1)
        possible = bad[:, 0] & saves.any(1)
        sets.append(possible)
        comparison.append(
            dict(
                continuation=name,
                n=len(ix),
                unsafe=bad[:, 0].sum(),
                possible=possible.sum(),
                shared_with_guide=(sets[0] & possible).sum(),
                best_agreement=(oracle == mat("teacher").argmax(1)).mean(),
                violation_flips=(bad != mat("teacher_bad")).sum(),
                save_flips=(saves != mat("teacher_save")).sum(),
                hold=util[:, 0].mean(),
                oracle=util.max(1).mean(),
                teacher_regret=(util.max(1) - util[ix, mat("teacher").argmax(1)]).mean(),
            )
        )
        for (arm, seed), g in groups.items():
            assert [(int(r["seed"]), int(r["state"])) for r in g] == [
                (BASE[2] + i // 6, i % 6) for i in ix
            ]
            p = np.array([int(r["selected"]) for r in g])
            delta = (util[ix, p] - util[:, 0]).reshape(-1, 6).mean(1)
            out.append(
                dict(
                    continuation=name,
                    arm=arm,
                    fit=seed,
                    possible=possible.sum(),
                    acted=(p != 0).sum(),
                    rescued=(possible & saves[ix, p]).sum(),
                    missed=(possible & (p == 0)).sum(),
                    adverse=(~bad[:, 0] & bad[ix, p]).sum(),
                    **interval(delta),
                )
            )
    return comparison, out


def impulse_stats():
    from .impulse import FORCES, METHODS
    from .impulse import jobs as cases

    rows = read("impulse")
    ids = defaultdict(set)
    assert len(rows) == len(cases())
    for r, (seed, f, m, fit) in zip(rows, cases()):
        assert (int(r["seed"]), int(r["force"]), r["method"], int(r["fit"])) == (seed, f, m, fit)
        ids[seed, f].add(r["pair"])
    assert all(len(x) == 1 for x in ids.values())
    means = []
    effects = []
    for m in METHODS:
        base = {}
        for f in FORCES:
            g = [r for r in rows if r["method"] == m and int(r["force"]) == f]
            seeds = sorted({r["seed"] for r in g})
            values = {}
            for key in ("success", "fall", "effective_m", "sustained", "active", "tracking"):
                a = np.array([np.mean([float(r[key]) for r in g if r["seed"] == s]) for s in seeds])
                values[key] = a.mean()
                if f == 0:
                    base[key] = a
                else:
                    effects.append(dict(method=m, force=f, metric=key, **interval(a - base[key])))
            means.append(
                dict(
                    method=m,
                    force=f,
                    n=len(g),
                    before_push=sum(int(r["fall"]) and int(r["steps"]) <= 30 for r in g),
                    challenged=sum(int(r["challenged"]) for r in g),
                    recovered=sum(int(r["recovered"]) for r in g),
                    **values,
                )
            )
    return means, effects
