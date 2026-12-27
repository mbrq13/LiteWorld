"""Verify packaged reset evidence and reject any reserved scenario in the release."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ALLOWED = {201, 211, 221, 212, 213, 214, 215}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    for line in (args.results / "archives.sha256").read_text().splitlines():
        expected, path = line.split()
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Invalid archive checksum: {path}")
    keys = set()
    rows = set()
    for artifact in ("replay.zip", "checkpoints.zip"):
        with ZipFile(args.results / artifact) as archive:
            manifest = json.loads(archive.read("sha256.json"))
            if set(archive.namelist()) != {*manifest, "sha256.json"}:
                raise ValueError("Wrong archive manifest")
            for name, digest in manifest.items():
                blob = archive.read(name)
                if hashlib.sha256(blob).hexdigest() != digest:
                    raise ValueError(f"Invalid archive member: {name}")
                if name.endswith(".json") and Path(name).name.startswith(("cts.", "moe.")):
                    for row in json.loads(blob):
                        key = row["key"]
                        if key // 1_000_000 not in ALLOWED:
                            raise ValueError(f"Reserved or unexpected key: {key}")
                        pair = key, row["policy"]
                        if pair in rows:
                            raise ValueError(f"Duplicate actor row: {pair}")
                        rows.add(pair)
                        keys.add(key)
            print(artifact, len(manifest), "members verified")
    if (len(keys), len(rows)) != (472, 944):
        raise ValueError(f"Incomplete scenario archive: {len(keys)} keys, {len(rows)} rows")
    print("All 472 independent keys and 944 actor rows verified.")


if __name__ == "__main__":
    main()
