"""Zero-shot proprioception-only speed intervention on RoboGauge's observation copy."""

from collections import deque

import numpy as np

from liteworld.cf.control import decide
from liteworld.data.episodes import history_row


def install(p, log):
    build = p.robot.build_observation
    history = deque(maxlen=10)
    last = np.zeros(3)
    offset = 0.0
    tick = 0

    def adapted(sim, goal):
        nonlocal offset, tick, last
        obs = build(sim, goal)
        ref = obs[6:9].copy() / [2.0, 2.0, 0.25]
        a = sim.proprio
        if p.first_reset:
            history.clear()
            last = np.zeros(3)
            tick = 0
            offset = 0.0
            return obs
        if tick % 5 == 0:
            # This benchmark has no depth or clearance sensor. Use a fixed stand height.
            s = np.r_[
                a.base.lin_vel[:2],
                a.imu.ang_vel[2],
                obs[3:5],
                a.imu.ang_vel[:2],
                0.30,
                a.base.lin_vel[2],
            ]
            h = history_row(s, a.joint.pos, a.joint.vel, p.robot.last_action, last)
            if not history:
                history.extend([h] * 10)
            else:
                history.append(h)
            x = np.r_[np.stack(history).ravel(), np.zeros(300)]
            if ref[0] > 0.8:
                u, *_ = decide("blind", 131, "mean", x, ref, ref, last, external=True)
                offset = u[0] - ref[0]
            else:
                offset = 0.0
        tick += 1
        last = ref.copy()
        if ref[0] > 0.8:
            last[0] += offset
        log.append(abs(last[0] - ref[0]) > 0.001)
        obs[6] = 2 * last[0]
        return obs

    p.robot.build_observation = adapted
