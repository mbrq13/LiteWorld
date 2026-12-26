import json
import platform
import resource
from pathlib import Path
from time import perf_counter as clock

import mujoco as mj
import numpy as np
import torch

from liteworld.env.go2 import Go2


def benchmark():
    torch.set_num_threads(1)
    info = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        mujoco=mj.__version__,
        numpy=np.__version__,
        platform=platform.platform(),
    )
    if torch.cuda.is_available():
        a = torch.ones((512, 512), device="cuda")
        info.update(device=torch.cuda.get_device_name(), cuda_product=float((a @ a)[0, 0]))
        assert info["cuda_product"] == 512
    sim = Go2()
    print(info, flush=True)
    results = []
    for u in [[0.45, 0, 0], [1.0, 0, 0], [0.6, 0.4, 0], [0.6, 0, -0.8]]:
        sim.reset()
        start = clock()
        states = []
        for _ in range(50):
            states.append(sim.step(np.array(u))[0])
            if sim.fallen():
                raise RuntimeError("Base failed")
        elapsed = clock() - start
        mean = np.mean(states[10:], 0)[:3]
        result = dict(
            command=u,
            mean=mean.tolist(),
            displacement_m=sim.d.qpos[:2].tolist(),
            steps_s=2500 / elapsed,
        )
        print(result, flush=True)
        results.append(result)
        assert np.max(np.abs(mean - u)) < 0.33 and mean[0] > 0.22
    assert results[1]["mean"][0] > results[0]["mean"][0] + 0.3
    timing = []
    with torch.inference_mode():
        x = torch.zeros(1, 45)
        for _ in range(1000):
            t = clock()
            sim.actor(x)
            timing.append(1000 * (clock() - t))
    hz = np.mean([r["steps_s"] for r in results])
    info.update(
        validation=results,
        integrated_steps_s=hz,
        policy_ms_p50_p95=np.percentile(timing, [50, 95]).tolist(),
        policy_hz=1000 / np.mean(timing),
        single_worker_5k_s=250000 / hz,
        rss_mib=resource.getrusage(0).ru_maxrss / 1024,
    )
    Path("results/benchmark.json").write_text(json.dumps(info, indent=2))
    print(info)
