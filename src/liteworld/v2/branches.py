"""Offline interventions on fresh validation scenarios, never used by the planner."""

import json
from collections import deque

import numpy as np
import torch

from liteworld.data.episodes import history_row
from liteworld.v2.course import CourseSim, course
from liteworld.v2.data import OUT, resolution, write
from liteworld.v2.diagnostics import calibrated, table
from liteworld.v2.model import optics
from liteworld.v2.planner import points
from liteworld.v2.train import load


@torch.inference_mode()
def interventions():
    torch.set_num_threads(1)
    net = load("V")
    length = net.spec["length"]
    coeff = json.loads((OUT / "calibration.json").read_text())["V"]["collision"]
    sim = CourseSim()
    rows = []
    summary = []
    for seed in range(540000, 540030):
        task = course(seed, "barrier")
        ref = np.array([task.speed, 0.0, 0.0])
        state = sim.begin(task)
        feat = history_row(state, sim.d.qpos, sim.d.qvel, sim.action, np.zeros(3))
        hist = deque([feat] * length, maxlen=length)
        images = deque(maxlen=length)
        for t in range(37):
            image = sim.depth(resolution())
            if not images:
                images.extend([image] * length)
            else:
                images.append(image)
            obstacle = points(image, state)
            if obstacle is not None and obstacle[0] < 1.01:
                break
            state, a, _, _ = sim.advance(t, ref)
            hist.append(history_row(state, sim.d.qpos, sim.d.qvel, a[-1], ref))
        else:
            continue
        origin = sim.d.qpos.copy()
        h = torch.from_numpy(np.stack(hist))[None]
        d = optics(torch.from_numpy(np.stack(images)[[0, (length - 1) // 2, -1]]))[None]
        z = net.encode(h, d)[0]
        choices = np.array([[task.speed, vy, 0.0] for vy in (-0.6, 0.0, 0.6)])
        u = torch.tensor(choices, dtype=torch.float32)[:, None].expand(-1, 8, -1)
        logits = net.rollout(h[:, -1, :9], z, u)[1]
        prob = calibrated(net.risk(logits)[:, -1, 2].numpy(), coeff)
        hits = []
        for j, cmd in enumerate(choices):
            sim.begin(task)
            for i in range(t):
                sim.depth(resolution())
                sim.advance(i, ref)
            np.testing.assert_allclose(origin, sim.d.qpos, atol=1.0e-8)
            hit = False
            for step in range(t, t + 8):
                sim.depth(resolution())
                _, _, _, event = sim.advance(step, cmd)
                hit = hit or bool(event[2])
                if event[1]:
                    break
            hits.append(int(hit))
            rows.append(dict(seed=seed, start=t, vy=cmd[1], risk=prob[j], hit=int(hit)))
        summary.append((max(hits) != min(hits), hits[1], hits[np.argmin(prob)], np.ptp(prob)))
    table(OUT / "branches.csv", rows)
    a = np.asarray(summary)
    different = a[a[:, 0] == 1]
    write(
        OUT / "branches.json",
        dict(
            branch_points=len(a),
            different_outcomes=len(different),
            any_straight_hits=int(a[:, 1].sum()),
            selected_hits=int(a[:, 2].sum()),
            selected_safe_given_choice=int((different[:, 2] == 0).sum()),
            median_predicted_range=float(np.median(a[:, 3])),
        ),
    )
