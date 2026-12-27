"""Independent read-only reconstruction of the primary comparison from the replay zip.

Only NumPy is required. Output is CSV. Rates and bounds are fractions. Counts
refer to decisions or paired outcomes repeated across fits, except for keys.
"""

import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results" / "cc"
FAMILIES = ("impulse", "force", "friction", "payload", "actuator", "support", "sham")
PRIMARY = "static-conservative"


def load(archive, name):
    folder = f"datasets/cc/{name}/"
    manifest = json.loads(archive.read(folder + "manifest.json"))
    np.testing.assert_equal(manifest["bank"], list(range(12)))
    np.testing.assert_equal(manifest["fields"][0], "success")
    data = {k: [] for k in ("key", "kind", "c", "full", "early", "roll")}
    for i in range(0, manifest["n"], manifest["chunk"]):
        with np.load(io.BytesIO(archive.read(folder + f"{i:06d}.npz"))) as shard:
            for k in data:
                data[k].append(shard[k])
    return {k: np.concatenate(blocks) for k, blocks in data.items()}


def interval(delta, families):
    """Resample sorted keys within family, averaging methods' paired changes per key."""
    rng = np.random.default_rng(9401)
    samples = np.zeros(10_000)
    for family in sorted(families):
        d = delta[family].mean(axis=(1, 2))
        samples += rng.choice(d, size=(len(samples), len(d))).mean(axis=1)
    return np.percentile(samples / len(families), [2.5, 97.5])


def audit_split(archive, split, index, n):
    a, b = (load(archive, split + suffix) for suffix in ("1", "2"))
    names = FAMILIES[-1:] if split == "sham" else FAMILIES[:-1]
    keys = [index * 10**6 + FAMILIES.index(k) * 10**4 + j for k in names for j in range(n)]
    np.testing.assert_array_equal(a["key"], np.repeat(keys, 2))
    np.testing.assert_array_equal(a["kind"], np.repeat(names, n * 2))
    np.testing.assert_array_equal(a["c"], np.tile([0, 1], len(keys)))
    choices = json.loads((ROOT / f"{split}_choices.json").read_text())
    u, v, j = np.array([choices[f"{PRIMARY}_{s}"] for s in (11, 29, 47)]).T
    if min(u.min(), v.min(), j.min()) < 0 or not np.issubdtype(u.dtype, np.integer):
        raise ValueError("Expected nonnegative integer action and branch indices")
    for k in ("key", "kind", "c"):
        np.testing.assert_array_equal(b[k][j], np.repeat(a[k][:, None], 3, axis=1))
    np.testing.assert_array_equal(u, b["roll"][j])
    np.testing.assert_array_equal(u[a["early"]], 0)
    np.testing.assert_array_equal(v[b["early"][j]], 0)
    # The first branch with a nominal tail equals the no-op at the reached second probe.
    np.testing.assert_array_equal(a["full"][np.arange(len(u))[:, None], u], b["full"][j, 0])
    baseline = a["full"][:, 0, 0, None]
    actual = b["full"][j, v, 0]
    if split == "sham":
        np.testing.assert_array_equal(actual, 1)
        np.testing.assert_array_equal(baseline, 1)
        np.testing.assert_array_equal([u, v], 0)
    active = (u != 0).astype(int) + (v != 0)
    eligible = 2 - a["early"][:, None] - b["early"][j]
    with (ROOT / "summary.csv").open(newline="") as stream:
        summary = {
            (r["method"], r["controller"]): r for r in csv.DictReader(stream) if r["split"] == split
        }
    intervals = json.loads((ROOT / "intervals.json").read_text())[split][PRIMARY]
    for controller, cols in (("both", slice(None)), ("cts", slice(0, 1)), ("moe", slice(1, 2))):
        # Family, key, controller, fit. Frozen has only one copy per controller.
        frozen, selective, actions, allowed = [
            x.reshape(len(names), n, 2, -1)[:, :, cols]
            for x in (baseline, actual, active, eligible)
        ]
        delta = selective - frozen
        by_family = dict(zip(names, delta))
        for kind, group in [("all", slice(None)), *zip(names, range(len(names)))]:
            values = delta[group]
            lo, hi = interval(by_family, names if kind == "all" else [kind])
            mean = values.mean()
            if kind == "all":
                saved = intervals[controller]["dsuccess"]
                row = summary[PRIMARY, controller]
                np.testing.assert_equal(
                    [n * len(names), actions.sum(), allowed.sum()],
                    [int(row[k]) for k in ("keys", "active", "eligible")],
                )
                np.testing.assert_allclose(
                    [frozen.mean(), selective.mean()],
                    [float(summary[name, controller]["success"]) for name in ("frozen", PRIMARY)],
                    atol=1e-12,
                    rtol=0,
                )
                np.testing.assert_allclose(
                    [mean, lo, hi], [saved["mean"], saved["lo"], saved["hi"]], atol=1e-12, rtol=0
                )
            yield dict(
                split=split,
                controller=controller,
                kind=kind,
                keys=n * (len(names) if kind == "all" else 1),
                frozen=frozen[group].mean(),
                selective=selective[group].mean(),
                mean=mean,
                lo=lo,
                hi=hi,
                saved=(values > 0).sum(),
                lost=(values < 0).sum(),
                actions=actions[group].sum(),
                eligible=allowed[group].sum(),
            )


def audit():
    path = ROOT / "replay.zip"
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != (ROOT / "replay.sha256").read_text().split()[0]
    ):
        raise ValueError("Replay archive SHA-256 mismatch")
    with ZipFile(path) as archive:
        for split, index, n in (("id", 7, 96), ("ood", 8, 48), ("sham", 9, 160)):
            yield from audit_split(archive, split, index, n)


if __name__ == "__main__":
    rows = list(audit())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
