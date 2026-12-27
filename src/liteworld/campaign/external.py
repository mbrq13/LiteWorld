"""Verify optional published HIM and DreamWaQ exports in capped Go2 simulation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from liteworld.campaign.physics import ClippedSim
from liteworld.campaign.screen import END, PROBE, setup, table

CATALOG = Path("results/cc/gauge/exports.json")
ASSETS = Path(".cache/cda/actors")
CONTROLLERS = ("him21", "dreamwaq119.5")


class ExternalGo2(ClippedSim):
    def __init__(self, controller):
        if controller not in CONTROLLERS:
            raise ValueError(f"Unknown external controller {controller}")
        exports = json.loads(CATALOG.read_text())["exports"]
        spec = exports[controller]
        path = ASSETS / f"{controller}.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError(f"Wrong checkpoint: {path}")
        super().__init__("cts")
        actor = torch.jit.load(str(path), map_location="cpu").eval()
        actor.reset()
        if list(actor.history.shape) != spec["history_shape"] or torch.count_nonzero(actor.history):
            raise ValueError("Unexpected controller reset state")
        self._actors.pop("cts")
        self._actors[controller] = actor
        self.controller = controller


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    for controller in CONTROLLERS:
        sim = ExternalGo2(controller)
        for idx, (family, level, count) in enumerate((("sham", 0, 32), ("force", 185, 16))):
            for index in range(count):
                seed = 117_000_000 + idx * 10_000 + index
                setup(sim, family, level, seed)
                sim.run(PROBE)
                snap = sim.snapshot()
                early = sim.metrics()["fall"] >= 0
                sim.run(END)
                score = sim.metrics()
                sim.restore(snap)
                sim.run(END)
                if score != sim.metrics() or not np.isfinite(sim.data.qpos).all():
                    raise ValueError("Invalid external no-op continuation")
                rows.append(
                    {
                        "controller": controller,
                        "family": family,
                        "key": seed,
                        "early": int(early),
                        "progress_m": float(sim.data.qpos[0]),
                        **score,
                    }
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table(args.output, rows)
    for controller in CONTROLLERS:
        for family in ("sham", "force"):
            group = [
                r["success"]
                for r in rows
                if r["controller"] == controller and r["family"] == family
            ]
            print(controller, family, sum(group), len(group))


if __name__ == "__main__":
    main()
