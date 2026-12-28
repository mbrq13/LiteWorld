import argparse
import json
import sys
from pathlib import Path

from liteworld.campaign.watchdog import LABEL, lock, read

ROOT = Path("runs/gpu_rl")
GPU = Path("/home/mbrq/Personal/LiteWorld/.cache/cc/gpu.lock")


def main():
    p = argparse.ArgumentParser(prog="liteworld gpu-rl")
    p.add_argument(
        "command",
        choices=["benchmark", "train", "resume", "evaluate", "visualize", "status", "watchdog"],
    )
    p.add_argument("--run", default="pilot")
    p.add_argument("--worlds", type=int, default=256)
    p.add_argument("--steps", type=int, default=32768)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--horizon", type=int, default=32)
    p.add_argument("--seed", type=int, default=20261227)
    p.add_argument("--base", choices=["cts", "moe"], default="cts")
    p.add_argument("--mode", choices=["uniform", "diverse", "sgs"], default="uniform")
    p.add_argument("--reward", choices=["dense", "sparse", "hybrid"], default="hybrid")
    p.add_argument("--plan", type=Path, default=Path("configs/gpu_rl/queue.json"))
    a = p.parse_args()
    if (
        not LABEL.fullmatch(a.run)
        or a.run in (".", "..")
        or min(a.worlds, a.steps, a.batch, a.horizon) < 1
    ):
        p.error("invalid run or size")
    if a.command == "status":
        print(
            json.dumps(
                [read(f) for f in sorted(ROOT.glob("*/progress.json"))]
                + [read(ROOT / "queue.json")],
                indent=2,
            )
        )
        return
    if a.command == "watchdog":
        from .monitor import supervise

        return supervise(a.plan)
    if a.command == "evaluate":
        from .evaluation import evaluate

        return evaluate(a.run, False)
    with lock(GPU) as claim:
        if not claim:
            sys.exit(75)
        if a.command == "benchmark":
            from .bench import benchmark

            return benchmark()
        if a.command in ("train", "resume"):
            from .train import train

            return train(a)
        from .evaluation import evaluate

        evaluate(a.run, a.command == "visualize")


if __name__ == "__main__":
    main()
