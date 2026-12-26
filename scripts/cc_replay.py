"""Archive and verify the released matched branch data without fitting or simulating."""

import argparse
import hashlib
import json
from zipfile import ZIP_STORED, ZipFile, ZipInfo

import numpy as np

from liteworld.cc import study
from liteworld.cc.film import load_data
from liteworld.cc.report import PRIMARY, outcomes, stack, verdict
from liteworld.cc.screen import DATA, OUT, ROOT

STAGES = (
    "preflight",
    "calibration",
    "expansion",
    "validation",
    "train1",
    "selection",
    "rollin",
    "train2",
    "margin",
    "id1",
    "id2",
    "ood1",
    "ood2",
    "sham1",
    "sham2",
)


def require(flag, message):
    if not flag:
        raise ValueError(message)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive():
    names = list(STAGES)
    if (DATA / "validation_original").is_dir():
        names.append("validation_original")
    dest = OUT / "replay.zip"
    tmp = dest.with_suffix(".tmp")
    with ZipFile(tmp, "w", compression=ZIP_STORED) as z:
        for name in names:
            folder = DATA / name
            m = study.read(folder / "manifest.json")
            blocks = sorted(folder.glob("*.npz"))
            if name != "validation_original":
                require(len(blocks) == (m["n"] + m["chunk"] - 1) // m["chunk"], name)
            for p in [folder / "manifest.json", *blocks]:
                z.writestr(ZipInfo(p.relative_to(ROOT).as_posix()), p.read_bytes())
    if dest.exists():
        require(checksum(tmp) == checksum(dest), "Different existing archive")
        tmp.unlink()
    else:
        tmp.replace(dest)
    (OUT / "replay.sha256").write_text(checksum(dest) + "  results/cc/replay.zip\n")


def unpack():
    dest = OUT / "replay.zip"
    require(checksum(dest) == (OUT / "replay.sha256").read_text().split()[0], "Corrupt archive")
    with ZipFile(dest) as z:
        for key in z.namelist():
            path = ROOT / key
            require(path.resolve().is_relative_to(DATA.resolve()), "Invalid replay path")
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = z.read(key)
            if path.exists():
                require(path.read_bytes() == payload, f"Refusing to overwrite {path}")
            else:
                with path.open("xb") as f:
                    f.write(payload)


def verify():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    deploy = study.read(OUT / "deployment.json")
    gate = study.read(OUT / "authority.json")
    study.require_bank(deploy, gate["bank"])
    for name, digest in deploy["weights"].items():
        require(checksum(study.WEIGHTS / name) == digest, name)
    from liteworld.cc.stats import authority

    val = load_data("validation")
    check = authority(val)
    require(json.loads(json.dumps(check)) == {k: gate[k] for k in check}, "Authority mismatch")
    require(check["passed"], "Unauthorized bank")
    for stage in STAGES:
        d = load_data(stage)
        if stage in STAGES[4:]:
            manifest = study.read(DATA / stage / "manifest.json")
            require(manifest["bank"] == deploy["bank"], stage)
        split = dict(
            preflight=1,
            calibration=2,
            expansion=2,
            validation=3,
            train1=4,
            rollin=4,
            train2=4,
            selection=5,
            margin=6,
            id1=7,
            id2=7,
            ood1=8,
            ood2=8,
            sham1=9,
            sham2=9,
        )
        if stage != "rollin":
            require(np.all(d["key"] // 1000000 == split[stage]), "Split collision")
    primary = {}
    for split, count in (("id", 1152), ("ood", 576), ("sham", 320)):
        a, b = load_data(split + "1"), load_data(split + "2")
        choices = study.read(OUT / (split + "_choices.json"))
        first = study.select(a, deploy)
        second = study.select(b, deploy)
        require(choices.keys() == first.keys() == second.keys(), "Missing methods")
        require(len(a["key"]) == count, "Missing trials")
        trajectories = []
        for method, rows in choices.items():
            d = outcomes(a, b, rows)
            np.testing.assert_array_equal(d["first"], first[method])
            np.testing.assert_array_equal(d["second"], second[method][d["row"]])
            if method.startswith(PRIMARY + "_"):
                trajectories.append(d)
        require(len(trajectories) == 3, "Missing seeds")
        primary[split] = stack(trajectories)
        print(split, len(a["key"]), len(b["key"]), len(choices), "methods including seeds")
    result = verdict(primary["id"], primary["sham"])
    require(result == study.read(OUT / "decision.json"), "Primary result mismatch")
    print("Verified paired decisions and primary test. Improvement gate passed =", result["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("archive", "unpack", "verify"))
    args = parser.parse_args()
    {"archive": archive, "unpack": unpack, "verify": verify}[args.operation]()
