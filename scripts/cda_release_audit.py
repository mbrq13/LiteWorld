"""Verify a release branch preserves history and excludes common private artifacts."""

import argparse
import hashlib
import io
import json
import re
import subprocess
from pathlib import PurePosixPath
from zipfile import ZipFile

BASE = "a0d3fdb"
HISTORICAL = "8082ab1"
BINARY_EXTENSIONS = {".gif", ".mp4", ".pdf", ".png", ".zip"}
SECRET = re.compile(
    rb"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|"
    rb"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|"
    rb"AKIA[A-Z0-9]{16}|sk-[A-Za-z0-9_-]{25,})\b"
)


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout


def check_archive(path, content):
    with ZipFile(io.BytesIO(content)) as archive:
        files = archive.namelist()
        if len(files) != len(set(files)):
            raise ValueError(f"Archive contains duplicate names: {path}")
        if path.endswith("authority_replay.zip"):
            metadata = json.loads(archive.read("verified.json"))
            hashes = metadata["shards"]
            marker = "verified.json"
        else:
            marker = "sha256.json"
            hashes = json.loads(archive.read(marker))
        if set(files) != {*hashes, marker}:
            raise ValueError(f"Archive inventory mismatch: {path}")
        for name, expected in hashes.items():
            p = PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts or "\\" in name:
                raise ValueError(f"Invalid archive path: {name}")
            payload = archive.read(name)
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError(f"Archive entry digest mismatch: {name}")
            if p.suffix in (".json", ".csv", ".txt"):
                if SECRET.search(payload) or b"/home/mbrq/" in payload:
                    raise ValueError(f"Private data in archive text: {name}")
            elif not path.endswith("checkpoints.zip") or p.suffix not in (".pt", ".npz"):
                raise ValueError(f"Unexpected archive member: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", default="HEAD", nargs="?")
    args = parser.parse_args()
    target = args.release
    for base in (BASE, HISTORICAL):
        git("merge-base", "--is-ancestor", base, target)
    changes = git("diff", "--name-status", "-z", "--no-renames", BASE, target).split(b"\0")[:-1]
    checked = 0
    for status, name in zip(changes[::2], changes[1::2]):
        path = name.decode()
        p = PurePosixPath(path)
        if status != b"A" and path not in ("README.md", "docs/THIRD_PARTY.md"):
            raise ValueError(f"Release altered a historical path: {path}")
        if p.parts[0] in (".cache", "runs", "assets", "datasets") or p.name.startswith(".env"):
            raise ValueError(f"Unexpected local artifact in release: {path}")
        content = git("show", f"{target}:{path}")
        if len(content) >= 25 * 1024 * 1024:
            raise ValueError(f"Oversize release file: {path}")
        if p.suffix not in BINARY_EXTENSIONS and (b"\0" in content or SECRET.search(content)):
            raise ValueError(f"Unexpected binary or possible secret: {path}")
        checked += 1
    for checksum in ("authority_replay.sha256", "development.sha256"):
        reference = git("show", f"{target}:results/cda/{checksum}")
        for line in reference.decode().splitlines():
            expected, name = line.split()
            blob = git("show", f"{target}:{name}")
            if hashlib.sha256(blob).hexdigest() != expected:
                raise ValueError(f"Archive digest mismatch: {name}")
            check_archive(name, blob)
    print(f"Verified both historical ancestors and audited {checked} release paths.")


if __name__ == "__main__":
    main()
