import gc
import json
import time
from pathlib import Path

import torch

from .env import Env


def benchmark():
    path = Path("results/gpu_rl/benchmark.json")
    records = []
    for n in (8, 16, 32, 64, 128, 256, 512):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        if torch.cuda.mem_get_info()[0] < 1300 * 2**20:
            break
        start = time.monotonic()
        e = Env(n)
        policy = (
            torch.nn.Sequential(
                torch.nn.Linear(69, 128), torch.nn.ELU(), torch.nn.Linear(128, 12), torch.nn.Tanh()
            )
            .cuda()
            .requires_grad_(False)
        )

        def run(count, e=e, policy=policy):
            for _ in range(count):
                _, f, t = e.step(policy(e.observe()) * 0.1)
                e.reset(f | t)
            torch.cuda.synchronize()

        run(16)
        warm = time.monotonic() - start
        rates = []
        for _ in range(3):
            start = time.monotonic()
            run(48)
            rates.append(round(n * 48 / (time.monotonic() - start), 1))
        assert torch.isfinite(e.p.q).all()
        free, total = torch.cuda.mem_get_info()
        row = dict(
            n=n,
            warm=warm,
            tps=rates,
            used_MB=(total - free) >> 20,
            peak_MB=torch.cuda.max_memory_allocated() >> 20,
            reserved_MB=torch.cuda.memory_reserved() >> 20,
            mean_height=e.p.q[:, 2].mean().item(),
        )
        print(row, flush=True)
        records.append(row)
        path.write_text(json.dumps(records, indent=2))
        del run, e, policy
        gc.collect()
        if free < 1200 * 2**20:
            break


if __name__ == "__main__":
    benchmark()
