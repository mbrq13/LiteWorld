"""Export the completed development evidence with an explicit file allowlist."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from liteworld.campaign.authority import verified_panel
from liteworld.campaign.pilot import SPLITS

SHARD = re.compile(r"(?:cts|moe)\.(?:force|sham)\.\d{4}\.json")
FIT = re.compile(
    r"(?:paired|risk|absolute|utility)-(?:behavior(?:-response)?|both|sensors)\.(?:11|29|47)\.(?:pt|json)"
)


def sources(root):
    pilot = root / "pilot"
    for phase in SPLITS:
        descriptor = pilot / f"{phase}.json"
        directory = pilot / phase
        verified_panel(descriptor, directory)
        yield descriptor
        marker = directory / "verified.json"
        yield marker
        for name in json.loads(marker.read_bytes())["shards"]:
            yield directory / name
    yield pilot / "pilot_design.json"
    for name in ("pilot.json", "selection_decisions.csv", "validation_decisions.csv"):
        yield pilot / name

    early = root / "early-force"
    for split in (115, 116):
        group = sorted((early / str(split)).glob("*.*.*.json"))
        if len(group) != 20 or any(not SHARD.fullmatch(p.name) for p in group):
            raise ValueError(f"Incomplete early-force replay split: {split}")
        yield from group
    for name in ("early_force.json", "decisions.csv"):
        yield early / name

    for path in (
        root / "residual-early-force" / name
        for name in ("exploration.json", "decisions.csv", "summary.json")
    ):
        yield path


def checkpoint_sources(root):
    for role, expected in (("pilot", 21), ("early-force", 9)):
        weights = sorted((root / role).glob("*.pt"))
        if len(weights) != expected:
            raise ValueError(f"Expected {expected} fitted weights for {role}")
        for path in weights:
            if not FIT.fullmatch(path.name):
                raise ValueError(f"Unexpected checkpoint {path}")
            manifest = path.with_suffix(".json")
            yield path
            if role == "pilot" or manifest.exists():
                record = json.loads(manifest.read_bytes())
                if hashlib.sha256(path.read_bytes()).hexdigest() != record["weights_sha256"]:
                    raise ValueError(f"Invalid checkpoint digest for {path}")
                yield manifest
    for seed in (11, 29, 47):
        yield root / "residual-early-force" / f"policy-{seed}.npz"


def archive(paths, root, output, *, license_file=None):
    temp = output.with_suffix(".tmp")
    inventory = {p.relative_to(root).as_posix(): p.read_bytes() for p in paths}
    if license_file:
        inventory["LICENSE.txt"] = license_file.read_bytes()
    with ZipFile(temp, "w", compression=ZIP_DEFLATED) as z:
        for name, binary in sorted(inventory.items()):
            z.writestr(ZipInfo(name), binary, compress_type=ZIP_DEFLATED)
        index = {name: hashlib.sha256(data).hexdigest() for name, data in inventory.items()}
        z.writestr(ZipInfo("sha256.json"), json.dumps(index, sort_keys=True))
    temp.replace(output)
    return f"{hashlib.sha256(output.read_bytes()).hexdigest()}  {output.as_posix()}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    root, output = args.runs, args.results
    digest = archive(sources(root), root, output / "development_replay.zip")
    digest += archive(
        checkpoint_sources(root),
        root,
        output / "checkpoints.zip",
        license_file=output / "CHECKPOINT_LICENSE.txt",
    )
    (output / "development.sha256").write_text(digest)


if __name__ == "__main__":
    main()
