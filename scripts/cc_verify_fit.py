"""Read-only CPU audit for the frozen CC deployment and its five fit-stage tables."""

import csv
import hashlib
import inspect
import json
import os
from pathlib import Path

import numpy as np
import torch
from numpy.testing import assert_allclose, assert_array_equal

from liteworld.cc import learn, screen, sim, study

ROOT = Path(os.environ["LW_CC_ROOT"])
OUT = ROOT / "results/cc"
WEIGHTS = ROOT / "runs/cc"
KINDS = ("impulse", "force", "friction", "payload", "actuator", "support")
BANK = tuple(range(12))
NAMES = (
    "noop stop accelerate left right extend crouch hips_left hips_right catch level brace".split()
)
PILOTS = ("direct", "quantile", "rank", "gru")
SEEDS = (11, 29, 47)
STAGES = ("train1", "selection", "rollin", "train2", "margin")
ARMS = ("static", "aggregate")


def read(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    return digest(path.read_bytes())


def jobs(levels, split, indices):
    return [
        (split, kind, levels[kind][0], i, c, BANK)
        for kind in KINDS
        for i in indices
        for c in (0, 1)
    ]


def replay(name, tasks, registry):
    """Check task identities, shard alignment and scenario draws without running physics."""
    assert name in STAGES
    folder = ROOT / "datasets/cc" / name
    prefix = name == "rollin"
    fn = study.prefix_only if prefix else study.decision
    source = "".join(inspect.getsource(f) for f in (fn, screen.branches, screen.metric, screen.key))
    chunk = 16 if prefix else 8
    manifest = dict(
        n=len(tasks),
        tasks=digest(repr(tasks).encode()),
        fields="success survival error energy return fall onset tilt".split(),
        actions=NAMES + ["switch"],
        groups=["noop"] + ["command"] * 4 + ["joint"] * 4 + ["feedback"] * 3 + ["switch"],
        chunk=chunk,
        sim=file_hash(Path(sim.__file__)),
        bank=list(BANK),
        columns=NAMES,
        collector=digest(source.encode()),
    )
    assert read(folder / "manifest.json") == manifest, name
    paths = [folder / f"{i:06}.npz" for i in range(0, len(tasks), chunk)]
    assert sorted(folder.glob("*.npz")) == paths
    blocks = []
    for i, path in enumerate(paths):
        with np.load(path, allow_pickle=False) as archive:
            block = dict(archive)
        for field, values in block.items():
            assert len(values) == min(chunk, len(tasks) - i * chunk), (path, field)
            if values.dtype.kind == "f":
                assert np.isfinite(values).all(), (path, field)
        blocks.append(block)
    d = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    base = tasks if prefix else [j for j, _ in tasks]
    keys = [s * 1_000_000 + KINDS.index(k) * 10_000 + i for s, k, _, i, _, _ in base]
    draws = [np.random.default_rng(key) for key in keys]
    speed = np.array([2 * g.uniform(0.45, 0.85) for g in draws], np.float32)
    assert d["x"].shape == (len(tasks), 10, 45) and d["early"].dtype == bool
    assert_array_equal(d["x"][:, -1, 6], speed)
    assert_array_equal(d["c"], [j[4] for j in base])
    if prefix:
        assert_array_equal(d["steps"], 850)
    else:
        assert_array_equal(d["key"], keys)
        assert_array_equal(d["kind"], [j[1] for j in base])
        assert_array_equal(d["level"], [j[2] for j in base])
        assert_array_equal(d["roll"], [r for _, r in tasks])
        tick = np.where(d["roll"] == -1, 85, 105)
        assert_array_equal(d["steps"], 10 * (tick + len(BANK) * (185 - tick)))
        f = d["full"]
        assert f.shape == (len(tasks), len(BANK), 8)
        onset = np.array([g.integers(75, 80) for g in draws])
        assert (f[:, :, 6] == onset[:, None]).all()
        assert np.isin(f[:, :, 0], [0, 1]).all() and (f[:, :, 0] <= f[:, :, 1]).all()
        fall = f[:, :, 5]
        assert_array_equal(f[:, :, 1], fall < 0)
        assert (((fall >= 0) & (fall < tick[:, None])) == d["early"][:, None]).all()
        # Falls before the scoring window incur the maximum penalty throughout.
        count = (d["roll"] > 0).astype(int)[:, None] + (np.arange(len(BANK)) > 0)
        failed = (fall >= 0) & (fall < 160)
        assert_allclose(f[:, :, 4][failed], -0.2 - 0.02 * count[failed], atol=1e-12)
    (event,) = [r for r in registry if r["event"] == name]
    assert event["manifest"] == manifest["tasks"] and event["rows"] == len(tasks)
    assert event["total_steps"] == event["executed_steps"] == d["steps"].sum()
    print(
        name,
        len(paths),
        "shards",
        len(tasks),
        "rows",
        int(d["early"].sum()),
        "early",
        event["total_steps"],
        "steps",
        round(event["seconds"], 2),
        "s",
        "payload",
        digest(b"".join(d[k].tobytes() for k in sorted(d))),
    )
    if name == "train2":
        extreme = np.abs(d["x"]) > 100
        affected = extreme.any((1, 2))
        print(
            "abs(input) > 100",
            affected.sum(),
            "rows",
            "already failed",
            d["early"][affected].sum(),
            "controllers",
            np.unique(d["c"][affected]),
            "features",
            np.flatnonzero(extreme.any((0, 1))),
            "keys",
            np.unique(d["key"][affected]),
            "nominal",
            np.count_nonzero(affected & (d["roll"] == 0)),
        )
    return d


def scores(model, data, swap=False):
    c = data["c"]
    s = learn.predict(model, data["x"], 1 - c if swap else c)
    assert s.shape == (len(c), len(BANK)) and np.isfinite(s).all()
    if model.kind == "risk":
        assert ((0 <= s) & (s <= 1)).all()
    else:
        assert_array_equal(s[:, 0], 0)
    return s


def greedy(model, data):
    return np.where(data["early"], 0, scores(model, data).argmax(1))


def checkpoint(name, seed, kind, rows, registry, use_id=None):
    """Bind every model to the independently assembled ordered training labels."""
    stem = f"{name}_{seed}"
    model = learn.load(WEIGHTS / f"{stem}.pt", device="cpu")
    f = rows["full"]
    inputs = (rows["x"], rows["c"], f[:, :, 4], f[:, :, 0])
    meta = dict(
        kind=kind,
        seed=seed,
        bank=NAMES,
        steps=240 if name.startswith("pilot_") else 480,
        use_id=use_id,
        n=len(f),
        learner=file_hash(Path(learn.__file__)),
        replay=digest(b"".join(v.tobytes() for v in inputs)),
    )
    assert read(WEIGHTS / f"{stem}.json") == meta, stem
    (event,) = [
        r for r in registry if r["event"] == "fit" and r["name"] == name and r["seed"] == seed
    ]
    assert all(event[k] == v for k, v in meta.items()), stem
    assert model.kind == kind and model.actions == len(BANK) and not model.training
    assert all(torch.isfinite(t).all() for t in model.state_dict().values())
    mask = not name.startswith("source") if use_id is None else use_id
    assert model.use_id.item() == int(mask), stem
    x = rows["x"].astype(np.float64)
    mu, sd = x.mean((0, 1)), np.maximum(x.std((0, 1)), 0.03)
    actual = np.stack([model.mu.numpy(), model.sd.numpy()])
    assert_allclose(actual, [mu, sd], atol=2e-6, rtol=2e-5, err_msg=stem)
    error = np.abs(actual - [mu, sd])
    print(
        stem,
        len(f),
        meta["steps"],
        int(mask),
        meta["replay"],
        "max stats error",
        f"{error.max():.3g}",
        "in SD units",
        f"{(error / sd).max():.3g}",
        "max SD",
        f"{sd.max():.4g}",
    )
    return model


def pilots(train, selection, registry):
    with (OUT / "pilots.csv").open() as stream:
        table = list(csv.DictReader(stream))
    assert len(table) == len(PILOTS) * len(SEEDS)
    models, means = {}, {}
    f = selection["full"]
    y = f[:, :, 4]
    for kind in PILOTS:
        utilities, choices = [], []
        for seed in SEEDS:
            model = checkpoint(f"pilot_{kind}", seed, kind, train, registry)
            models[kind, seed] = model
            a = greedy(model, selection)
            choices.append(a)
            m = f[np.arange(len(a)), a]
            metrics = dict(
                rate=np.mean(a != 0),
                success=m[:, 0].mean(),
                utility=m[:, 4].mean(),
                gain=np.mean(m[:, 4] - y[:, 0]),
                regret=np.mean(y.max(1) - m[:, 4]),
            )
            (row,) = [r for r in table if r["kind"] == kind and int(r["seed"]) == seed]
            for field, value in metrics.items():
                assert value == float(row[field]), (kind, seed, field)
            utilities.append(metrics["utility"])
        means[kind] = np.mean(utilities)
        print(
            kind,
            "utilities",
            utilities,
            "mean",
            means[kind],
            "seed disagreements",
            int((np.ptp(choices, axis=0) > 0).sum()),
        )
    winner = max(PILOTS, key=means.get)
    assert read(OUT / "architecture.json") == dict(winner=winner, bank=list(BANK))
    return winner, {s: models[winner, s] for s in SEEDS}


def second_rows(base, prefix, winner, models, registry):
    choices = {"static": np.zeros(len(base), dtype=int)}
    choices.update({str(s): greedy(models[s], prefix) for s in SEEDS})
    lock = read(OUT / "rollins.json")
    assert lock == dict(
        kind=winner,
        bank=list(BANK),
        rule=inspect.getsource(study.pick),
        first_actions={k: v.tolist() for k, v in choices.items()},
        sha256=[file_hash(WEIGHTS / f"pilot_{winner}_{s}.pt") for s in SEEDS],
    )
    print(
        "roll-in seed disagreements",
        int((np.ptp([choices[str(s)] for s in SEEDS], axis=0) > 0).sum()),
    )
    unique = dict.fromkeys((j, int(a[i])) for i, j in enumerate(base) for a in choices.values())
    data = replay("train2", list(unique), registry)
    index = {pair: i for i, pair in enumerate(unique)}
    out = {}
    for name, a in choices.items():
        idx = [index[j, int(action)] for j, action in zip(base, a)]
        out[name] = {k: v[idx] for k, v in data.items()}
        fall = out[name]["full"][:, 0, 5]
        assert_array_equal(prefix["early"], (fall >= 0) & (fall < 85))
        assert_array_equal(out[name]["roll"], a)
        # History at 105 contains the final four frames of the first override.
        x = out[name]["x"]
        assert_array_equal(x[a == 1, :4, 6], 0)
        assert_array_equal(x[a == 2, :4, 6], 2)
        for action, value in ((3, 1.3), (4, -1.3)):
            assert_array_equal(x[a == action, :4, 7], np.float32(value))
    return out


def margin_rule(label, gain, risk, d, params):
    """Reconstruct every calibration row, including abstentions, without learn.calibrate."""
    y = d["full"][:, :, 4]
    n = len(y)
    assert params["n"] == n and params["actions"] == len(BANK)
    assert (
        params["risk_cap"] == 0.5 and params["min_selected"] == 16 and params["se_penalty"] == 2.5
    )
    valid = risk <= np.minimum(0.5, risk[:, :1])
    valid[:, 0] = True
    best = np.where(valid, gain, -np.inf).argmax(1)
    proposal = np.where(d["early"], 0, best)
    rows = np.arange(n)
    thresholds = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8]
    assert [r["margin"] for r in params["grid"]] == thresholds[::-1]
    candidates = [(0.0, None, np.zeros(n, int))]
    for row in params["grid"]:
        threshold = row["margin"]
        action = np.where(gain[rows, proposal] > threshold, proposal, 0)
        selected = np.count_nonzero(action)
        delta = y[rows, action] - y[:, 0]
        mean = delta.sum() / n
        se = np.sqrt(np.sum((delta - mean) ** 2) / (n * (n - 1)))
        adjusted = mean - 2.5 * se
        assert row["selected"] == selected
        assert_allclose(
            [row["mean"], row["se"], row["adjusted"]], [mean, se, adjusted], rtol=0, atol=1e-12
        )
        if selected >= 16:
            candidates.append((adjusted, threshold, action))
    _, margin, selected = max(candidates, key=lambda v: v[0])
    assert params["margin"] == margin, label
    raw = np.where(d["early"], 0, gain.argmax(1))
    print(
        label,
        "raw / feasible / selected",
        *(np.count_nonzero(a) for a in (raw, proposal, selected)),
        "margin",
        margin,
        "best grid",
        max(params["grid"], key=lambda r: r["adjusted"]),
        "different active action",
        np.count_nonzero((selected != 0) & (selected != raw)),
    )
    return raw, selected


def refits(train, second, prefix, margin, deploy, registry):
    kind = deploy["kind"]
    with (OUT / "budget.csv").open() as stream:
        budget = list(csv.DictReader(stream))
    assert len(budget) == len(ARMS) * len(SEEDS)
    target = {f"{arm}_{seed}" for arm in ARMS for seed in SEEDS}
    assert set(deploy["calibration"]) == target
    picks = study.select(margin, deploy)
    checked = set()
    for seed in SEEDS:
        predictions = {}
        for arm in ARMS:
            label = f"{arm}_{seed}"
            extra = second["static" if arm == "static" else str(seed)]
            data = {k: np.concatenate((train[k], extra[k])) for k in train}
            if arm == "static":
                static = data
            for field in ("key", "c", "kind", "level", "steps"):
                assert_array_equal(data[field], static[field])
            costs = dict(
                rows=len(data["key"]),
                nominal_physics_budget=int(data["steps"].sum() + prefix["steps"].sum()),
                changed_rollins=int((extra["roll"] > 0).sum()),
                failed_probes=int(data["early"].sum()),
                updates_per_refit=480,
            )
            (record,) = [r for r in budget if r["arm"] == arm and int(r["seed"]) == seed]
            assert all(int(record[k]) == v for k, v in costs.items()), label
            model = checkpoint(arm, seed, kind, data, registry)
            risk = checkpoint(arm + "_risk", seed, "risk", data, registry)
            s, r = scores(model, margin), scores(risk, margin)
            raw, take = margin_rule(label, s, r, margin, deploy["calibration"][label])
            predictions[arm] = raw
            predictions[arm + "-conservative"] = take
            if arm == "static":
                predictions["risk"] = np.where(margin["early"], 0, r.argmin(1))
            roll = greedy(model, prefix)
            conservative = learn.choose(
                scores(model, prefix), scores(risk, prefix), deploy["calibration"][label]
            )
            conservative[prefix["early"]] = 0
            prior = second[str(seed)]["roll"]
            sd = model.sd.numpy()[33:]
            reachable_sd = data["x"][~data["early"], :, 33:].std((0, 1), dtype=np.float64)
            print(
                label,
                costs,
                "raw / conservative vs pilot",
                np.count_nonzero(roll != prior),
                np.count_nonzero(conservative != prior),
                "conservative nonzero / same active action",
                np.count_nonzero(conservative),
                np.count_nonzero((conservative == prior) & (prior > 0)),
                "largest absolute input, reachable / failed",
                *(
                    np.max(np.abs(data["x"][data["early"] == failed]), initial=0)
                    for failed in (False, True)
                ),
                "prior action SD range",
                sd.min(),
                sd.max(),
                "reachable SD range",
                reachable_sd.min(),
                reachable_sd.max(),
            )
        for name in ("standard0", "standard1", "direct0", "direct1", "source0", "source1"):
            if name == "direct1" and kind == "direct":
                predictions[name] = predictions["static"]
                continue
            flag = int(name[-1])
            if name.startswith("source"):
                source = {k: v[static["c"] == flag] for k, v in static.items()}
                model = checkpoint(name, seed, kind, source, registry)
            else:
                model = checkpoint(name, seed, name[:-1], static, registry, bool(flag))
            s = scores(model, margin)
            assert np.array_equal(s, scores(model, margin, swap=True)) == (model.use_id.item() == 0)
            predictions[name] = np.where(margin["early"], 0, s.argmax(1))
        for name, action in predictions.items():
            label = f"{name}_{seed}"
            assert_array_equal(action, picks[label], err_msg=label)
            checked.add(label)
        for suffix in ("", "-conservative"):
            left, right = (predictions[arm + suffix] for arm in ARMS)
            print(
                seed, suffix or "raw", "margin arm disagreements", np.count_nonzero(left != right)
            )
    assert set(picks) - checked == {"frozen", "oracle", "heuristic"}
    assert all(not a[margin["early"]].any() for a in picks.values())
    print("matched selector decisions", len(checked) * len(margin["c"]))


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert study.WEIGHTS == WEIGHTS
    gate = read(OUT / "authority.json")
    levels = read(OUT / "levels.json")
    assert (
        file_hash(OUT / "authority.json")
        == "6527eff3c830820c43f93f38a59ae8c759405da9da78aedd0329fe96f60cb02d"
    )
    assert gate["passed"] and levels == gate["level_lock"] and tuple(levels) == KINDS
    assert gate["bank"] == list(BANK) and gate["authorized_actions"] == NAMES
    deploy = read(OUT / "deployment.json")
    assert (
        file_hash(OUT / "deployment.json")
        == "5bab7097729a5af7de50c4dac7dc87ffe794c9e34d7351573158501571bfc310"
    )
    assert deploy["bank"] == list(BANK) and deploy["actions"] == NAMES
    assert deploy["seeds"] == list(SEEDS)
    assert deploy["selector"] == digest(inspect.getsource(study.select).encode())
    print("deployment", file_hash(OUT / "deployment.json"), "selector", deploy["selector"])
    registry = []
    with (OUT / "registry.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            registry.append(record)
            if record["event"] == "frozen":
                break
    assert registry[-1]["event"] == "frozen"
    events = [r["event"] for r in registry]
    assert events.index("pi_authorization") < events.index("train1")
    assert registry[events.index("oracle_gate")]["passed"]
    fits = [r for r in registry if r["event"] == "fit"]
    expected = [f"pilot_{k}" for k in PILOTS] + [
        "static",
        "aggregate",
        "static_risk",
        "aggregate_risk",
        "standard0",
        "standard1",
        "direct0",
        "source0",
        "source1",
    ]
    if deploy["kind"] != "direct":
        expected.append("direct1")
    stems = {f"{name}_{s}" for name in expected for s in SEEDS}
    assert len(fits) == len(stems) and {f"{r['name']}_{r['seed']}" for r in fits} == stems
    assert {p.stem for p in WEIGHTS.glob("*.pt")} == stems
    assert {p.stem for p in WEIGHTS.glob("*.json")} == stems
    assert deploy["weights"] == {f"{s}.pt": file_hash(WEIGHTS / f"{s}.pt") for s in stems}
    order = [event for event in events if event in (*STAGES, "fit")]
    assert order == ["train1", "selection"] + ["fit"] * 12 + ["rollin", "train2", "margin"] + [
        "fit"
    ] * (len(fits) - 12)
    print(
        len(fits),
        "fits",
        round(sum(r["seconds"] for r in fits), 2),
        "s",
        sum(r["steps"] for r in fits),
        "updates",
        registry[-1],
    )

    train = replay("train1", [(j, -1) for j in jobs(levels, 4, range(80))], registry)
    selection = replay("selection", [(j, -1) for j in jobs(levels, 5, range(32))], registry)
    winner, models = pilots(train, selection, registry)
    assert winner == deploy["kind"] == registry[-1]["kind"]
    base = jobs(levels, 4, range(80, 160))
    prefix = replay("rollin", base, registry)
    second = second_rows(base, prefix, winner, models, registry)
    tasks = [(j, -1 if j[3] % 4 < 2 else 0) for j in jobs(levels, 6, range(96)) if j[4] == j[3] % 2]
    margin = replay("margin", tasks, registry)
    groups = [set(d["key"]) for d in (train, selection, second["static"], margin)]
    assert list(map(len, groups)) == [480, 192, 480, 576]
    assert len(set.union(*groups)) == sum(map(len, groups))
    refits(train, second, prefix, margin, deploy, registry)
    assert registry[-1]["margins"] == {k: v["margin"] for k, v in deploy["calibration"].items()}
    print("PASS")


if __name__ == "__main__":
    main()
