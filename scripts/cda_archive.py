"""Archive complete validated Go2 authority shards and derive matched contrasts."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from liteworld.campaign.physics import FIXED, SHAPED
from liteworld.campaign.screen import table
from liteworld.cc.stats import paired

DURATION_PAIRS = ("extend", "boost", "stance")


def verify(directory, archive):
    metadata = json.loads((directory / "verified.json").read_text())
    rows = []
    with ZipFile(archive, "x") as out:
        sources = {"verified.json": (directory / "verified.json").read_bytes()}
        for name, expected_hash in metadata["shards"].items():
            data = (directory / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected_hash:
                raise ValueError(f"Wrong digest for {name}")
            sources[name] = data
            rows.extend(json.loads(data))
        if len(rows) != metadata["n"]:
            raise ValueError("Authority archive is incomplete")
        for name in sorted(sources):
            out.writestr(ZipInfo(name), sources[name], compress_type=ZIP_DEFLATED)
    return rows


def contrast(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["controller"], r["family"], r["level"]].append(r)
    for (controller, family, level), trial in sorted(grouped.items()):
        libraries = {
            "fixed": FIXED,
            "shaped": FIXED + SHAPED,
            "duration": FIXED + SHAPED + tuple(name + ":45" for name in DURATION_PAIRS),
        }
        result = {"controller": controller, "family": family, "level": level, "n": len(trial)}
        baselines, eligible = [], []
        library_saves = defaultdict(list)
        duration_pairs = defaultdict(list)
        for r in trial:
            branches = {a["action"]: a["success"] for a in r["branches"]}
            nominal = branches["noop"]
            baselines.append(nominal)
            eligible.append(1 - r["early"])
            for name, bank in libraries.items():
                library_saves[name].append(max(branches.get(a, 0) for a in bank) - nominal)
            for a in DURATION_PAIRS:
                difference = branches.get(a + ":45", nominal) - branches.get(a, nominal)
                duration_pairs[a].append(difference)
        result.update(baseline=sum(baselines), eligible=sum(eligible))
        result.update({name + "_saves": sum(vals) for name, vals in library_saves.items()})
        for name, diffs in duration_pairs.items():
            result.update(
                {
                    name + "_extra_saves": sum(d > 0 for d in diffs),
                    name + "_extra_losses": sum(d < 0 for d in diffs),
                }
            )
        yield result


def severity_sensitivity(rows):
    result = {}
    for c in ("cts", "moe"):
        subset = [r for r in rows if r["controller"] == c and r["family"] != "sham"]
        deltas = []
        strata = []
        for row in subset:
            branches = row["branches"]
            deltas.append(max(b["success"] for b in branches) - branches[0]["success"])
            strata.append(f"{row['family']}/{row['level']}")
        # Each family has either one 64-key cell or two 32-key cells. Preserve these weights.
        import numpy as np

        from liteworld.cc.stats import _resamples

        groups = []
        labels = sorted(set(strata))
        for name in labels:
            groups.append(np.array([d for d, s in zip(deltas, strata) if s == name]))
        samples = np.zeros(10_000)
        for i, batch, w in _resamples([len(g) for g in groups]):
            samples[batch] += w @ groups[i] / len(subset)
        result[c] = {
            "mean": float(np.mean(deltas)),
            "lower95": float(np.quantile(samples, 0.025)),
            "upper95": float(np.quantile(samples, 0.975)),
            "family_resampling": paired(
                deltas, [r["key"] for r in subset], [r["family"] for r in subset]
            ),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    archive = args.output / "authority_replay.zip"
    args.output.mkdir(parents=True, exist_ok=True)
    rows = verify(args.shards, archive)
    table(args.output / "authority_by_level.csv", list(contrast(rows)))
    (args.output / "severity_sensitivity.json").write_text(
        json.dumps(severity_sensitivity(rows), indent=2) + "\n"
    )
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (args.output / "authority_replay.sha256").write_text(f"{digest}  {archive.as_posix()}\n")


if __name__ == "__main__":
    main()
