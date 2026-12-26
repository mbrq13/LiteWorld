"""Controller-specific roll-ins, budget matching and frozen decision rules."""

import fcntl
import hashlib
import inspect
import json
import multiprocessing as mp
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from . import learn
from .screen import (
    ACTIONS,
    ALL,
    OUT,
    ROOT,
    branches,
    collect,
    jobs,
    key,
    log,
    simulator,
    table,
    write,
)

SEEDS = (11, 29, 47)
PILOTS = ("direct", "quantile", "rank", "gru")
WEIGHTS = ROOT / "runs/cc"


def read(path):
    return json.loads(path.read_text())


def locked(path, data):
    if path.exists():
        if read(path) != json.loads(json.dumps(data)):
            raise ValueError(f"Frozen artifact differs at {path}")
    else:
        write(path, data)


def subset(d, idx):
    return {k: v[idx] for k, v in d.items()}


def join(*parts):
    return {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}


def labels(d):
    return dict(x=d["x"], c=d["c"], y=d["full"][:, :, 4], success=d["full"][:, :, 0])


def decision(job):
    """First or induced second probe. roll=-1 denotes the first decision."""
    (split, k, v, i, c, bank), roll = job
    seed = key(split, k, i)
    sim = simulator(c)
    sim.reset(k, v, seed, ood=split == 8)
    sim.run(85)
    tick = 85 if roll < 0 else 105
    if roll >= 0:
        if roll and sim.metrics()["fall"] >= 0:
            raise ValueError("Nonzero action after failure")
        sim.run(105, bank[roll])
    h = sim.history()
    failed = sim.metrics()["fall"] >= 0
    full, _ = branches(sim, tick, bank)
    return dict(
        key=seed,
        c=c,
        kind=k,
        level=v,
        x=h,
        early=failed,
        full=full,
        roll=roll,
        steps=10 * (tick + len(bank) * (185 - tick)),
    )


def probes(pool, name, base, actions):
    """Collect the union of reached decision states. Return index per method and key."""
    tasks = []
    indices = {m: [] for m in actions}
    for i, job in enumerate(base):
        seen = {}
        for method, a in actions.items():
            choice = int(a[i])
            if choice not in seen:
                seen[choice] = len(tasks)
                tasks.append((job, choice))
            indices[method].append(seen[choice])
    return collect(pool, name, tasks, decision, chunk=8), indices


def first(pool, name, base):
    return collect(pool, name, [(j, -1) for j in base], decision, chunk=8)


def fit(data, name, kind, seed, bank, steps=480, use_id=None):
    """One atomic checkpoint per short fit. A crashed fit repeats from its seed."""
    d = labels(data)
    path = WEIGHTS / f"{name}_{seed}.pt"
    meta = dict(
        kind=kind,
        seed=seed,
        bank=[ACTIONS[a] for a in bank],
        steps=steps,
        use_id=use_id,
        n=len(data["c"]),
        replay=hashlib.sha256(b"".join(v.tobytes() for v in d.values())).hexdigest(),
        learner=hashlib.sha256(Path(learn.__file__).read_bytes()).hexdigest(),
    )
    locked(path.with_suffix(".json"), meta)
    if not path.exists():
        if (OUT / "deployment.json").exists():
            raise RuntimeError("No further fitting after model freeze")
        with Path(".cache/cc/gpu.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            t = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            model = learn.fit(d, kind, seed, steps, "cuda", use_id=use_id)
            if not torch.isfinite(
                torch.cat([p.detach().flatten() for p in model.parameters()])
            ).all():
                raise ValueError("Nonfinite fit")
            tmp = path.with_suffix(".tmp")
            learn.save(model, tmp)
            tmp.replace(path)
            log(
                "fit",
                name=name,
                seconds=time.monotonic() - t,
                peak_bytes=torch.cuda.max_memory_allocated(),
                **meta,
            )
    return learn.load(path)


def score(model, d):
    return learn.predict(model, d["x"], d["c"])


def pick(d, scores):
    return np.where(d["early"], 0, scores.argmax(1))


def realized(d, a):
    return d["full"][np.arange(len(a)), a]


def authority():
    from .audit import verify_amendment
    from .stats import authority as analyze

    levels = read(OUT / "levels.json")
    if not (OUT / "validation.csv").exists():
        raise RuntimeError("Complete the independent screen first")
    d = collect(None, "validation", jobs(3, levels, 48, ALL), chunk=8)
    verify_amendment()
    for field in ("key", "kind", "c", "level"):
        idx = {"kind": 1, "level": 2, "c": 4}
        expected = [
            key(j[0], j[1], j[3]) if field == "key" else j[idx[field]]
            for j in jobs(3, levels, 48, ALL)
        ]
        np.testing.assert_array_equal(d[field], expected)
    result = analyze(d)
    result["level_lock"] = levels
    result["authorized_actions"] = [ACTIONS[a] for a in result["bank"]]
    result["validation_digest"] = hashlib.sha256(d["full"].tobytes()).hexdigest()
    locked(OUT / "authority.json", result)
    log("oracle_gate", passed=result["passed"], bank=result["bank"])
    return levels, tuple(result["bank"]) if result["passed"] else (0,)


def pilots(data, val, bank):
    rows = []
    candidates = {}
    for kind in PILOTS:
        models = {}
        for seed in SEEDS:
            model = fit(data, "pilot_" + kind, kind, seed, bank, steps=240)
            models[seed] = model
            a = pick(val, score(model, val))
            m = realized(val, a)
            y = labels(val)["y"]
            rows.append(
                dict(
                    kind=kind,
                    seed=seed,
                    rate=(a != 0).mean(),
                    success=m[:, 0].mean(),
                    utility=m[:, 4].mean(),
                    gain=(m[:, 4] - y[:, 0]).mean(),
                    regret=(y.max(1) - m[:, 4]).mean(),
                )
            )
        candidates[kind] = models
    table(OUT / "pilots.csv", rows)
    winner = max(PILOTS, key=lambda k: np.mean([r["utility"] for r in rows if r["kind"] == k]))
    locked(OUT / "architecture.json", dict(winner=winner, bank=bank))
    return winner, candidates[winner]


def train(pool, levels, bank):
    train_jobs = jobs(4, levels, 160, bank)
    first_jobs = [j for j in train_jobs if j[3] < 80]
    next_jobs = [j for j in train_jobs if j[3] >= 80]
    train1 = first(pool, "train1", first_jobs)
    val = first(pool, "selection", jobs(5, levels, 32, bank))
    kind, policies = pilots(train1, val, bank)
    prefix = collect(pool, "rollin", next_jobs, prefix_only)
    rolls = {"static": np.zeros(len(next_jobs), int)}
    for seed, model in policies.items():
        rolls[seed] = pick(prefix, score(model, prefix))
    locked(
        OUT / "rollins.json",
        dict(
            kind=kind,
            bank=bank,
            rule=inspect.getsource(pick),
            first_actions={str(k): v.tolist() for k, v in rolls.items()},
            sha256=[
                hashlib.sha256((WEIGHTS / f"pilot_{kind}_{s}.pt").read_bytes()).hexdigest()
                for s in SEEDS
            ],
        ),
    )
    second, indices = probes(pool, "train2", next_jobs, rolls)
    margin_jobs = [
        (j, -1 if j[3] % 4 < 2 else 0) for j in jobs(6, levels, 96, bank) if j[4] == j[3] % 2
    ]
    margin = collect(pool, "margin", margin_jobs, decision, chunk=8)
    assert len(np.unique(margin["key"])) == len(margin_jobs)
    static = join(train1, subset(second, indices["static"]))
    calibration = {}
    budgets = []
    for seed in SEEDS:
        agg = join(train1, subset(second, indices[seed]))
        for arm, d in [("static", static), ("aggregate", agg)]:
            assert np.array_equal(d["key"], static["key"])
            assert np.array_equal(d["steps"], static["steps"])
            budgets.append(
                dict(
                    arm=arm,
                    seed=seed,
                    rows=len(d["key"]),
                    nominal_physics_budget=int(d["steps"].sum() + prefix["steps"].sum()),
                    changed_rollins=int((d["roll"] > 0).sum()),
                    failed_probes=int(d["early"].sum()),
                    updates_per_refit=480,
                )
            )
            model = fit(d, arm, kind, seed, bank)
            risk = fit(d, arm + "_risk", "risk", seed, bank)
            scores = score(model, margin)
            scores[margin["early"]] = 0
            calibration[f"{arm}_{seed}"] = learn.calibrate(
                scores, score(risk, margin), labels(margin)["y"]
            )
        for target in ("direct", "standard"):
            for use_id in (False, True):
                if target == "direct" and kind == "direct" and use_id:
                    continue
                fit(static, target + str(int(use_id)), target, seed, bank, use_id=use_id)
        for c in (0, 1):
            fit(subset(static, static["c"] == c), f"source{c}", kind, seed, bank)
    table(OUT / "budget.csv", budgets)
    locked(
        OUT / "deployment.json",
        dict(
            bank=bank,
            actions=[ACTIONS[a] for a in bank],
            kind=kind,
            seeds=SEEDS,
            selector=hashlib.sha256(inspect.getsource(select).encode()).hexdigest(),
            calibration=calibration,
            weights={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(WEIGHTS.glob("*.pt"))
            },
        ),
    )
    log("frozen", kind=kind, margins={k: v["margin"] for k, v in calibration.items()})


def prefix_only(job):
    split, k, v, i, c, _ = job
    sim = simulator(c)
    sim.reset(k, v, key(split, k, i))
    sim.run(85)
    return dict(c=c, x=sim.history(), early=sim.metrics()["fall"] >= 0, steps=850)


@lru_cache(None)
def model(name, seed):
    return learn.load(WEIGHTS / f"{name}_{seed}.pt")


def select(d, deploy):
    """Only oracle consumes outcomes. Early termination masks are applied last."""
    bank = deploy["actions"]
    h = d["x"][:, -1]
    choice = next(bank.index(a) for a in ("catch", "stop", "extend", "switch") if a in bank)
    unstable = (np.linalg.norm(h[:, 3:5], axis=1) > 0.18) | (
        np.linalg.norm(h[:, :2], axis=1) * 4 > 1.5
    )
    picks = {
        "frozen": np.zeros(len(h), int),
        "heuristic": unstable.astype(int) * choice,
        "oracle": d["full"][:, :, 4].argmax(1),
    }
    for seed in SEEDS:
        for arm in ("static", "aggregate"):
            s = score(model(arm, seed), d)
            r = score(model(arm + "_risk", seed), d)
            if arm == "static":
                picks[f"risk_{seed}"] = r.argmin(1)
            picks[f"{arm}_{seed}"] = s.argmax(1)
            picks[f"{arm}-conservative_{seed}"] = learn.choose(
                s, r, deploy["calibration"][f"{arm}_{seed}"]
            )
        for name in ("standard0", "standard1", "direct0", "direct1", "source0", "source1"):
            source = "static" if name == "direct1" and deploy["kind"] == "direct" else name
            picks[f"{name}_{seed}"] = score(model(source, seed), d).argmax(1)
    return {name: np.where(d["early"], 0, a) for name, a in picks.items()}


def evaluate(pool, levels):
    deploy = read(OUT / "deployment.json")
    bank = tuple(deploy["bank"])
    require_bank(deploy, read(OUT / "authority.json")["bank"])
    if deploy["selector"] != hashlib.sha256(inspect.getsource(select).encode()).hexdigest():
        raise ValueError("Selector changed after freeze")
    for name, digest in deploy["weights"].items():
        if hashlib.sha256((WEIGHTS / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed checkpoint {name}")
    for split, name, count in [(7, "id", 96), (8, "ood", 48), (9, "sham", 160)]:
        base = jobs(split, levels if split != 9 else {"sham": [0]}, count, bank)
        a = first(pool, name + "1", base)
        p = select(a, deploy)
        b, index = probes(pool, name + "2", base, p)
        q = select(b, deploy)
        out = {}
        for label, u in p.items():
            j = index[label]
            np.testing.assert_array_equal(b["key"][j], a["key"])
            np.testing.assert_array_equal(b["c"][j], a["c"])
            np.testing.assert_array_equal(b["roll"][j], u)
            np.testing.assert_array_equal(b["full"][j, 0], realized(a, u))
            out[label] = np.column_stack([u, q[label][j], j])
        locked(OUT / (name + "_choices.json"), {k: v.tolist() for k, v in out.items()})
        log("evaluated", split=name, episodes=len(base), unique_second_states=len(b["c"]))


def require_bank(deploy, expected):
    if list(deploy["bank"]) != list(expected) or deploy["actions"] != [
        ACTIONS[a] for a in expected
    ]:
        raise ValueError("Ordered bank mismatch")


def main():
    import sys

    torch.set_num_threads(1)
    Path(".cache/cc").mkdir(parents=True, exist_ok=True)
    levels, bank = authority()
    if len(bank) == 1 or "gate" in sys.argv:
        return
    with mp.get_context("spawn").Pool(int(os.getenv("LW_WORKERS", "2"))) as pool:
        if not (OUT / "deployment.json").exists():
            train(pool, levels, bank)
        if "fit" not in sys.argv:
            evaluate(pool, levels)


if __name__ == "__main__":
    main()
