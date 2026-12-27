"""Export allowlisted reset traces, metrics and compact pilot checkpoints."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from liteworld.campaign.watchdog import read
from liteworld.reset_learning.diagnostic import data

STAGES = (
    "calibration",
    "stress-calibration",
    "switch-calibration",
    "diagnostic/train",
    "diagnostic/validation",
    "diagnostic/nominal",
    "diagnostic/ood",
)
SHARD = re.compile(r"(?:cts|moe)\.\d{4}\.(?:json|npz)")
WEIGHT = re.compile(r"[a-z0-9.-]+\.(?:npz|pt)")


def zip_files(output, files, root):
    temporary = output.with_suffix(".tmp")
    digest = {}
    with ZipFile(temporary, "w") as bundle:
        for path in sorted(files):
            key = path.relative_to(root).as_posix()
            blob = path.read_bytes()
            digest[key] = hashlib.sha256(blob).hexdigest()
            bundle.writestr(ZipInfo(key), blob, compress_type=ZIP_DEFLATED)
        bundle.writestr(ZipInfo("sha256.json"), json.dumps(digest, sort_keys=True))
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    files = []
    for stage in STAGES:
        parent = args.runs / stage
        data(parent)
        files += [parent / name for name in ("manifest.json", "complete.json")]
        for name in read(parent / "complete.json")["files"]:
            if not SHARD.fullmatch(name):
                raise ValueError(f"Unexpected data path {name}")
            files.append(parent / name)
    zip_files(args.results / "replay.zip", files, args.runs)
    diag = args.runs / "diagnostic"
    weights = list((diag / "fits").glob("*.npz")) + list((diag / "neural").glob("*.pt"))
    if len(weights) != 108 or not all(WEIGHT.fullmatch(p.name) for p in weights):
        raise ValueError(f"Unexpected checkpoint inventory: {len(weights)}")
    zip_files(args.results / "checkpoints.zip", weights, args.runs)
    checksums = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.as_posix()}"
        for p in (args.results / "replay.zip", args.results / "checkpoints.zip")
    ]
    (args.results / "archives.sha256").write_text("\n".join(checksums) + "\n")


if __name__ == "__main__":
    main()
