"""Fetch only the frozen policy, model, meshes and license at a pinned revision."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = "https://raw.githubusercontent.com/yryr101/wty_go2_rl_gym/004304b8b77bf31461bc4910dc77e0432b492362/"


def fetch(item):
    name, sha = item
    path = Path("assets") / ("assets" if name.endswith(".obj") else "") / Path(name).name
    path.parent.mkdir(exist_ok=True, parents=True)
    data = path.read_bytes() if path.exists() else urlopen(ROOT + name, timeout=90).read()
    if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != sha:
        raise ValueError(f"Git blob mismatch for {name}")
    if not path.exists():
        path.write_bytes(data)
    print(path, hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, json.loads(Path("configs/assets.json").read_text()).items()))
