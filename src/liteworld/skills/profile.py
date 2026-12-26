"""Single-thread warm inference and instrumented simulator microbenchmarks."""

import platform
import resource
from time import perf_counter

import mujoco
import numpy as np
import torch

from liteworld.skills.learn import policy
from liteworld.skills.physical import OUT, system, write
from liteworld.skills.pool import scenario


def profile():
    torch.set_num_threads(1)
    model = "viable_131_160_clone"
    sim = system()
    samples = []
    for seed in (1030000, 1030001):
        c = scenario(seed)
        state = sim.begin(c)
        for t in range(30):
            x = np.zeros((1, 153), np.float32)
            x[0, : len(state)] = state
            start = perf_counter()
            sim.depth(80)
            img = perf_counter()
            policy(model, x)
            nn = perf_counter()
            state, *_ = sim.advance(t, np.array([c.speed, 0.0, 0.0]))
            end = perf_counter()
            if t >= 5:
                samples.append(np.diff([start, img, nn, end]) * 1000)
    a = np.array(samples)
    info = dict(
        cpu=next(
            line.split(":", 1)[1].strip()
            for line in open("/proc/cpuinfo")
            if line.startswith("model name")
        ),
        platform=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        torch=torch.__version__,
        mujoco=mujoco.__version__,
        threads=torch.get_num_threads(),
        samples=len(samples),
        rss_mib=resource.getrusage(0).ru_maxrss / 1024,
        steps_per_s=50000 / a[:, 2].mean(),
        **{
            name: dict(p50_ms=np.median(t), p95_ms=np.percentile(t, 95))
            for name, t in zip(("depth", "student", "physics_tick"), a.T)
        },
    )
    write(OUT / "profile.json", info)
