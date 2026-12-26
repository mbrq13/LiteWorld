"""Resumable preflight, calibration and first-probe diagnostic search."""

import csv
import hashlib
import inspect
import json
import multiprocessing as mp
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from .sim import ACTIONS, GROUPS, KINDS, LEVELS, Sim

ROOT = Path(os.getenv("LW_CC_ROOT", "."))
OUT = ROOT / "results/cc"
DATA = ROOT / "datasets/cc"
BASES = ("cts", "moe")
FIELDS = ("success", "survival", "error", "energy", "return", "fall", "onset", "tilt")
ALL = tuple(range(len(ACTIONS)))


def key(split, kind, i):
    if not 0 <= i < 10000:
        raise ValueError(i)
    return split * 1000000 + (*KINDS, "sham").index(kind) * 10000 + i


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def log(event, **data):
    OUT.mkdir(parents=True, exist_ok=True)
    obj = dict(event=event, utc=time.strftime("%FT%TZ", time.gmtime()), **data)
    print(json.dumps(obj), flush=True)
    with (OUT / "registry.jsonl").open("a") as f:
        print(json.dumps(obj, allow_nan=False), file=f)


@lru_cache(None)
def simulator(c, passive=True):
    return Sim(BASES[c], passive_after_fall=passive)


def metric(s):
    m = s.metrics()
    return [m[k] for k in FIELDS]


def branches(s, tick, bank):
    state = s.snapshot()
    short, full = [], []
    for a in bank:
        if full:
            s.restore(state)
        if tick == 85:
            s.run(135, a)
            short.append(metric(s))
            s.run(185)
        else:
            s.run(185, a)
        full.append(metric(s))
    return np.array(full), np.array(short)


def sample(job):
    split, kind, level, i, c, bank = job
    seed = key(split, kind, i)
    s = simulator(c, split > 2)
    s.reset(kind, level, seed, ood=split == 8)
    s.run(85)
    hist = s.history()
    early = s.metrics()["fall"] >= 0
    full, short = branches(s, 85, bank)
    return dict(
        key=seed,
        c=c,
        kind=kind,
        level=level,
        x=hist,
        early=early,
        full=full,
        short=short,
        steps=850 + len(bank) * 1000,
    )


def jobs(split, levels, count, bank=(0,)):
    return [
        (split, k, v, i, c, bank)
        for k, grid in levels.items()
        for v in grid
        for i in range(count)
        for c in range(2)
    ]


def collect(pool, name, tasks, fn=sample, chunk=16):
    """Keep aligned blocks. Prevent accidental reuse under a changed input."""
    start = time.monotonic()
    folder = DATA / name
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        tasks=hashlib.sha256(repr(tasks).encode()).hexdigest(),
        fields=list(FIELDS),
        actions=list(ACTIONS),
        groups=list(GROUPS),
        chunk=chunk,
        n=len(tasks),
        sim=hashlib.sha256(Path(__file__).with_name("sim.py").read_bytes()).hexdigest(),
    )
    if fn.__name__ in ("decision", "prefix_only"):
        # First/second-probe tasks contain column indices local to a gated bank.
        job = tasks[0] if fn.__name__ == "prefix_only" else tasks[0][0]
        manifest["bank"] = list(job[5])
        manifest["columns"] = [ACTIONS[i] for i in job[5]]
        source = "".join(inspect.getsource(f) for f in (fn, branches, metric, key))
        manifest["collector"] = hashlib.sha256(source.encode()).hexdigest()
    path = folder / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        # Pre-amendment curves used active motors after the absorbing event.
        original = "c2542fe67595eedef8f27f1557b871a8e4165c73d3073d3c20d3163ba34f67b3"
        if name in ("preflight", "calibration", "expansion") and old["sim"] == original:
            if not all((folder / f"{i:06}.npz").exists() for i in range(0, len(tasks), chunk)):
                raise ValueError("Incomplete historical calibration")
            manifest["sim"] = original
        if old != manifest:
            raise ValueError(f"Replay conflict at {folder}. Use a fresh LW_CC_ROOT")
    if not path.exists():
        write(path, manifest)
    blocks = []
    executed = 0
    for offset in range(0, len(tasks), chunk):
        path = folder / f"{offset:06}.npz"
        if not path.exists():
            rows = pool.map(fn, tasks[offset : offset + chunk], chunksize=1)
            block = {k: np.array([row[k] for row in rows]) for k in rows[0]}
            if any(
                v.dtype.hasobject or (v.dtype.kind == "f" and not np.isfinite(v).all())
                for v in block.values()
            ):
                raise ValueError("invalid replay")
            executed += int(block["steps"].sum())
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez_compressed(f, **block)
            path.with_suffix(".tmp").replace(path)
        with np.load(path) as z:
            blocks.append(dict(z))
    data = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    if executed:
        elapsed = time.monotonic() - start
        log(
            name,
            seconds=elapsed,
            executed_steps=executed,
            steps_per_sec=executed / elapsed,
            total_steps=int(data["steps"].sum()),
            rows=len(tasks),
            manifest=manifest["tasks"],
        )
    return data


def curves(d):
    rows = []
    for k in dict.fromkeys(d["kind"]):
        for v in np.unique(d["level"][d["kind"] == k]):
            mask = (d["kind"] == k) & (d["level"] == v)
            m = d["full"][mask, 0]
            fall = m[:, 5]
            rows.append(
                dict(
                    kind=k,
                    level=float(v),
                    n=len(m),
                    success=float(m[:, 0].mean()),
                    early=float(d["early"][mask].mean()),
                    pre=float(((fall >= 0) & (fall < m[:, 6])).mean()),
                    survival=float(m[:, 1].mean()),
                    error=float(m[:, 2].mean()),
                    energy=float(m[:, 3].mean()),
                    **{b: float(m[d["c"][mask] == c, 0].mean()) for c, b in enumerate(BASES)},
                )
            )
    return rows


def eligible(rows, k):
    group = sorted((r for r in rows if r["kind"] == k), key=lambda r: r["level"])
    return [r for r in group if r["early"] <= 0.1], group


def closest(rows):
    return min(rows, key=lambda r: (abs(r["success"] - 0.5), r["level"]))


def expand(rows):
    add = {}
    for k in KINDS:
        ok, group = eligible(rows, k)
        if not ok or any(0.2 <= r["success"] <= 0.8 for r in ok):
            continue
        best = closest(ok)
        v = best["level"]
        for a, b in zip(ok, ok[1:]):
            if (a["success"] - 0.5) * (b["success"] - 0.5) < 0:
                level = (a["level"] + b["level"]) / 2
                break
        else:
            if best["success"] > 0.5:
                v = ok[-1]["level"]
                upper = next((r["level"] for r in group if r["level"] > v), 2 * v)
                level = (v + upper) / 2
            else:
                level = ok[0]["level"] / 2
        if k in ("friction", "actuator"):
            level = min(1, level)
        if level not in LEVELS[k]:
            add[k] = [level]
    return add


def calibrate(pool):
    pre = collect(pool, "preflight", jobs(1, {"sham": [0]}, 32))
    row = curves(pre)[0]
    table(OUT / "preflight.csv", [row])
    if min(row[b] for b in BASES) < 0.9:
        raise RuntimeError("Frozen controller failed preflight")
    rows = curves(collect(pool, "calibration", jobs(2, LEVELS, 16)))
    extra = expand(rows)
    if extra:
        rows += curves(collect(pool, "expansion", jobs(2, extra, 16)))
    table(OUT / "calibration.csv", rows)
    levels = {
        k: [closest(ok or group)["level"]] for k in KINDS for ok, group in [eligible(rows, k)]
    }
    lock = OUT / "levels.json"
    if lock.exists() and levels != json.loads(lock.read_text()):
        raise RuntimeError("Existing level lock changed")
    if not lock.exists():
        write(lock, levels)
        log("levels_locked", levels=levels)
    return levels


def main():
    import torch

    torch.set_num_threads(1)
    with mp.get_context("fork").Pool(int(os.getenv("LW_WORKERS", "2"))) as pool:
        levels = calibrate(pool)
        d = collect(pool, "validation", jobs(3, levels, 48, ALL), chunk=8)
    rows = curves(d)
    table(OUT / "validation.csv", rows)
    passed = sum(0.2 <= r["success"] <= 0.8 for r in rows) >= 2 and d["early"].mean() <= 0.1
    log("discrimination", passed=bool(passed), early=float(d["early"].mean()))


if __name__ == "__main__":
    main()
