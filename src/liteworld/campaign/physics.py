"""Clipped Go2 continuations and causal residuals for a development ablation."""

import operator

import numpy as np

from liteworld.cc.sim import _HOME, _PULSE, ACTIONS, Sim

LIMITS = np.tile([23.7, 23.7, 45.43], 4)
FIXED = tuple(a for a in ACTIONS if a != "switch")
SHAPED = ("soft", "boost", "stance")


def demand_nm(obs, action):
    """PD demand at the control boundary, before torque limits and motor loss."""
    # q_des - q = .25 a - (q - q_home), qdot = obs[21:33] / .05.
    return 5 * action - 20 * obs[9:21] - 10 * obs[21:33]


def stance_weight(demand):
    """Positive calf extension effort is a continuous load proxy, not contact."""
    return np.clip(demand[2::3] / 8, 0, 1)


def correction(name, obs, action):
    """Joint offset (rad) from the acting policy's current *unmodified* output.

    Use only the public frame and the actor output, in FL, FR, RL, RR order.
    The boost fractions are hypotheses, never the simulator's motor gain.
    """
    demand = demand_nm(obs, action)
    if name == "soft":
        extra = 0.25 * demand
    elif name == "boost":
        extra = 0.75 * demand
    elif name == "stance":
        extra = 0.75 * demand * np.repeat(stance_weight(demand), 3)
    else:
        raise ValueError(name)
    # Don't spend residual authority in a direction already at saturation.
    room = np.maximum(0, LIMITS - np.abs(demand))
    bounded = np.sign(extra) * np.minimum(np.abs(extra), np.minimum(4, room))
    return (bounded / 20).astype(np.float32)


class ClippedSim(Sim):
    """Same exports and clock as CC, with pre-gain torque clipping on every step."""

    def __init__(self, controller):
        super().__init__(controller)
        self.model.actuator_ctrlrange[:] = np.column_stack((-LIMITS, LIMITS))
        self.model.actuator_ctrllimited[:] = True

    def pulse(self, end, name):
        """Apply one named action and continue under the same actor until end."""
        end = operator.index(end)
        if name in FIXED:
            return self.run(end, ACTIONS.index(name))
        t = self._trial
        if name not in SHAPED or t.tick < t.until or end <= t.tick:
            raise ValueError((name, t.tick, end))
        # Store the entire maneuver state in the existing checkpoint.
        t.maneuver, t.until = name, t.tick + _PULSE
        t.count += 1
        self.run(end)

    def _step(self, target):
        # Sim.run has appended the actual input and computed this actor's action.
        # Modify it before the parent PD loop and retain it for next tick's input.
        t = self._trial
        if t.maneuver in SHAPED:
            delta = correction(t.maneuver, t.frames[-1], t.last)
            t.last = t.last + 4 * delta
            target = _HOME + 0.25 * t.last
        super()._step(target)
