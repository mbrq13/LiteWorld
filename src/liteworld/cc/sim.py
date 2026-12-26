"""Matched counterfactual Go2 rollouts. See docs/cc/PHYSICS.md for conventions."""

import copy
import hashlib
import math
import operator
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from liteworld.controllers.base import HOME, ORDER

LEVELS = {
    "impulse": [8, 14, 20, 26, 32],  # N s
    "force": [25, 45, 65, 85, 110],  # N
    "friction": [0.50, 0.75, 0.90, 0.95, 0.99],  # fraction lost
    "payload": [3, 6, 9, 12, 15],  # kg
    "actuator": [0.20, 0.35, 0.50, 0.65, 0.80],  # fraction lost
    "support": [0.04, 0.10, 0.18, 0.28, 0.40],  # m
}
KINDS = tuple(LEVELS)
_COMMANDS = ("stop", "accelerate", "left", "right")
_JOINTS = {
    "extend": (0.0, -0.10, 0.20),
    "crouch": (0.0, 0.10, -0.20),
    "hips_left": (0.15, 0.0, 0.0),
    "hips_right": (-0.15, 0.0, 0.0),
}
_RESIDUALS = {k: np.tile(v, 4).astype(np.float32) for k, v in _JOINTS.items()}
_FEEDBACK = ("catch", "level", "brace")
ACTIONS = ("noop", *_COMMANDS, *_JOINTS, *_FEEDBACK, "switch")
GROUPS = (
    ("noop",)
    + ("command",) * len(_COMMANDS)
    + ("joint",) * len(_JOINTS)
    + ("feedback",) * len(_FEEDBACK)
    + ("switch",)
)

_ROOT = Path(".cache/cf/RoboGauge/resources")
_EXPORTS = {"cts": "go2_cts_max2_100k.pt", "moe": "go2_moe_cts_137k_0.6739.pt"}
_HOME = HOME.astype(np.float32)
_SPEC = mj.mjtState.mjSTATE_INTEGRATION
_DT = 0.002
_SKIP = 10
_PULSE = 15
_WINDOW = 25


def _asset(name):
    path = _ROOT / name
    hashes = {
        Path(filename): digest
        for digest, filename in (
            row.split() for row in Path("results/cf/gauge_assets.sha256").read_text().splitlines()
        )
    }
    if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path]:
        raise ValueError(f"Unexpected RoboGauge asset: {path}")
    return path


@lru_cache(maxsize=1)
def _template():
    # Keep the released meshes for rendering. The flat XML splits its visual
    # attributes across two <global> nodes that MuJoCo requires us to combine.
    path = _asset("robots/go2/go2.xml")
    robot = ET.parse(path).getroot()
    flat = ET.parse(_asset("terrains/flat.xml")).getroot()
    robot.find("compiler").set("meshdir", str((path.parent / "assets").resolve()))
    first, second = flat.findall("visual/global")
    first.attrib.update(second.attrib)
    flat.find("visual").remove(second)
    robot.extend([flat.find("visual"), flat.find("statistic")])
    robot.find("asset").extend(flat.find("asset"))
    world = robot.find("worldbody")
    world.append(flat.find("worldbody/light"))
    floor = ET.SubElement(world, "body", name="platform", mocap="true")
    floor.append(flat.find("worldbody/geom"))
    model = mj.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
    model.opt.timestep = _DT
    # Both Go2Config and Go2MoEConfig use the identity permutation.
    assert [model.joint(i + 1).name for i in range(12)] == [x + "_joint" for x in ORDER]
    assert [model.actuator(i).name for i in range(model.nu)] == ORDER
    assert np.array_equal(model.actuator_trnid[:, 0], np.arange(1, 13))
    return model


@dataclass
class _Trial:
    kind: str
    level: float
    speed: float
    onset: int
    bearing: float
    tick: int = 0
    maneuver: str = "noop"
    until: int = 0
    count: int = 0
    last: np.ndarray = field(default_factory=lambda: np.zeros(12, np.float32))
    frames: deque = field(default_factory=lambda: deque(maxlen=9))
    tail: deque = field(default_factory=lambda: deque(maxlen=_WINDOW))
    fall: int = -1
    min_cos: float = 1.0
    energy: float = 0.0


@dataclass
class _Snapshot:
    controller: str
    trial: _Trial
    integration: np.ndarray
    parameters: tuple
    memory: dict


def _feedback(obs, maneuver):
    # Positive pitch tips the body forward, positive roll to the right.
    # Use a short angular-rate lead on the projected gravity components.
    x = obs[3] + 0.10 * 4 * obs[1]
    y = obs[4] - 0.10 * 4 * obs[0]
    if maneuver == "catch":
        obs[6] = 2 * np.clip(obs[6] / 2 + 2.5 * x, -1, 1)
        obs[7] = 2 * np.clip(2.5 * y, -1, 1)
        obs[8] = np.clip(-0.5 * obs[2], -0.5, 0.5)
        return None
    # Increase extension on the low side. Brace adds symmetric preload.
    extension = np.array([x + y, x - y, -x + y, -x - y])
    extension = np.clip(0.65 * extension + (0.12 if maneuver == "brace" else 0), -0.2, 0.2)
    residual = np.zeros((4, 3), np.float32)
    residual[:, 1] = -0.5 * extension
    residual[:, 2] = extension
    return residual.ravel()


class Sim:
    """One reusable, serial CPU simulator. Reset before the first run."""

    def __init__(self, controller, *, passive_after_fall=True):
        self.passive_after_fall = passive_after_fall
        if controller not in _EXPORTS:
            raise ValueError(f"Unknown controller: {controller}")
        self.controller = controller
        self._other = "moe" if controller == "cts" else "cts"
        self.model = copy.copy(_template())
        self.data = mj.MjData(self.model)
        self._scratch = mj.MjData(self.model)
        self._base = self.model.body("base_link").id
        self._surface = [self.model.geom(g).id for g in ("floor", "FL", "FR", "RL", "RR")]
        self._nominal = self._parameters()
        self._actors = {
            name: torch.jit.load(str(_asset("models/go2/" + file)), map_location="cpu").eval()
            for name, file in _EXPORTS.items()
        }
        self._rotation = np.empty(9)

    def _parameters(self):
        m = self.model
        return (m.body_mass.copy(), m.geom_friction.copy(), m.actuator_gainprm.copy())

    def _set_parameters(self, parameters):
        m = self.model
        mass, friction, gain = parameters
        m.geom_friction[:] = friction
        m.actuator_gainprm[:] = gain
        if not np.array_equal(m.body_mass, mass):
            m.body_mass[:] = mass
            # mj_setConst uses qpos0. Do not let it overwrite the live state.
            mj.mj_setConst(m, self._scratch)

    def reset(self, kind, level, seed, ood=False):
        """Start at tick zero. Level is a physical value, not a grid index."""
        level = float(level)
        if kind == "sham":
            if level != 0:
                raise ValueError("Sham level must be zero")
        elif kind not in KINDS or not math.isfinite(level) or level <= 0:
            raise ValueError(f"Invalid perturbation: {kind}, {level}")
        elif kind in ("friction", "actuator") and level > 1:
            raise ValueError("Fractional loss exceeds one")
        rng = np.random.default_rng(seed)
        speed = rng.uniform(0.90, 1.00) if ood else rng.uniform(0.45, 0.85)
        self._trial = _Trial(
            kind, level, speed, int(rng.integers(75, 80)), rng.uniform(0, math.tau)
        )
        self._set_parameters(self._nominal)
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[7:] = HOME
        mj.mj_forward(self.model, self.data)
        for actor in self._actors.values():
            actor.reset()

    def snapshot(self):
        """Independent checkpoint at a control boundary, reusable in any order."""
        state = np.empty(mj.mj_stateSize(self.model, _SPEC))
        mj.mj_getState(self.model, self.data, state, _SPEC)
        # Both exports replace .history in forward(). It is absent from state_dict.
        memory = {name: actor.history.detach().clone() for name, actor in self._actors.items()}
        return _Snapshot(
            self.controller, copy.deepcopy(self._trial), state, self._parameters(), memory
        )

    def restore(self, snap):
        if self.controller != snap.controller:
            raise ValueError("Snapshot belongs to a different controller")
        self._set_parameters(snap.parameters)
        self._trial = copy.deepcopy(snap.trial)
        for name, actor in self._actors.items():
            actor.history = snap.memory[name].clone()
        mj.mj_setState(self.model, self.data, snap.integration, _SPEC)
        # Rebuild derived quantities for inspection/rendering, preserve warm start.
        mj.mj_forward(self.model, self.data)
        mj.mj_setState(self.model, self.data, snap.integration, _SPEC)

    def _input(self):
        t, d = self._trial, self.data
        obs = np.empty(45, np.float32)
        obs[:3] = 0.25 * d.qvel[3:6]
        w, x, y, z = d.qpos[3:7]
        obs[3:6] = (2 * (-z * x + w * y), -2 * (z * y + w * x), 1 - 2 * (w * w + z * z))
        obs[6:9] = (2 * t.speed, 0, 0)
        obs[9:21] = d.qpos[7:] - _HOME
        obs[21:33] = 0.05 * d.qvel[6:]
        obs[33:] = t.last
        name = t.maneuver
        residual = None
        if name == "stop":
            obs[6] = 0
        elif name == "accelerate":
            obs[6] = 2
        elif name in ("left", "right"):
            obs[7] = 1.30 if name == "left" else -1.30
        elif name in _RESIDUALS:
            residual = _RESIDUALS[name]
        elif name in _FEEDBACK:
            residual = _feedback(obs, name)
        return obs, residual

    def history(self):
        """Nine executed inputs and the causal input at this decision, oldest first."""
        frames = self._trial.frames
        h = np.zeros((10, 45), np.float32)
        if frames:
            h[9 - len(frames) : 9] = frames
        h[-1] = self._input()[0]
        return h

    def _shift(self):
        t, m, d = self._trial, self.model, self.data
        if t.kind in ("force", "impulse"):
            force = t.level if t.kind == "force" else t.level / (_SKIP * _DT)
            d.xfrc_applied[self._base, :2] = (
                force * math.cos(t.bearing),
                force * math.sin(t.bearing),
            )
        elif t.kind == "friction":
            # The higher-priority foot material overrides the plane at contact.
            m.geom_friction[self._surface, 0] *= 1 - t.level
        elif t.kind == "actuator":
            m.actuator_gainprm[:, 0] *= 1 - t.level
        elif t.kind == "payload":
            m.body_mass[self._base] += t.level
            mj.mj_setConst(m, self._scratch)
        elif t.kind == "support":
            # Retreat the plane. No impulse, forced foot trajectory or re-insertion
            # of colliders into the robot. Gravity and contacts determine touchdown.
            d.mocap_pos[0, 2] = -t.level

    def _step(self, target):
        m, d, t = self.model, self.data, self._trial
        q, v = d.qpos, d.qvel
        pos, vel = q[7:], v[6:]
        floor_z = d.mocap_pos[0, 2]
        low = 1.0
        work = 0.0
        for _ in range(_SKIP):
            if self.passive_after_fall and t.fall >= 0:
                d.ctrl.fill(0)
            else:
                d.ctrl[:] = 20.0 * (target - pos) - 0.5 * vel
            mj.mj_step(m, d)
            # Semi-implicit Euler advances each hinge by dt * its new velocity.
            work += np.abs(d.qfrc_actuator[6:] * vel).sum()
            up = 1 - 2 * (q[4] * q[4] + q[5] * q[5])
            low = min(low, up)
            if t.fall < 0 and (q[2] - floor_z < 0.16 or up < 0.5):
                t.fall = t.tick
        if abs(d.time - (t.tick + 1) * _SKIP * _DT) > 1e-8 or not math.isfinite(work):
            raise FloatingPointError(f"Invalid integration at tick {t.tick}")
        t.energy += float(work * _DT)
        t.min_cos = min(t.min_cos, float(low))
        mj.mju_quat2Mat(self._rotation, q[3:7])
        vx, vy, _ = self._rotation.reshape(3, 3).T @ v[:3]
        error = math.hypot(vx - t.speed, vy)
        t.tail.append((error, abs(v[5]), low, min(2.0, error) if t.fall < 0 else 2.0))

    @torch.inference_mode()
    def run(self, end, action=0):
        """Advance to absolute tick end. A new nonzero choice lasts exactly 15 ticks."""
        end, action = operator.index(end), operator.index(action)
        t = self._trial
        if end < t.tick or not 0 <= action < len(ACTIONS):
            raise ValueError("Invalid end tick or action")
        base, other = self._actors[self.controller], self._actors[self._other]
        if action:
            if t.tick < t.until or end == t.tick:
                raise ValueError("A maneuver needs a free, nonempty control interval")
            t.maneuver = ACTIONS[action]
            t.until = t.tick + _PULSE
            t.count += 1
            if t.maneuver == "switch":
                other.history = base.history.clone()
        while t.tick < end:
            if t.tick == t.onset:
                self._shift()
            obs, residual = self._input()
            t.frames.append(obs)
            actor = other if t.maneuver == "switch" else base
            out = actor(torch.from_numpy(obs)[None])
            if isinstance(out, tuple):  # MoE also returns auxiliary tensors.
                out = out[0]
            t.last = out[0].numpy()
            if residual is not None:
                t.last = t.last + 4 * residual
            self._step(_HOME + 0.25 * t.last)
            t.tick += 1
            if (t.kind == "impulse" and t.tick == t.onset + 1) or (
                t.kind == "force" and t.tick == t.onset + 30
            ):
                self.data.xfrc_applied[self._base, :2] = 0
            if t.tick == t.until:
                if t.maneuver == "switch":
                    base.history = other.history.clone()
                t.maneuver = "noop"
        # mj_step leaves derived data at the last substep's input state.
        # Use the same boundary convention as reset and restore, including forces.
        mj.mj_forward(self.model, self.data)

    def metrics(self):
        """Score the complete prefix ending at this boundary against the original goal."""
        t = self._trial
        survival = int(t.fall < 0)
        if t.tail:
            error, yaw, up, cost = np.array(t.tail).T
            mean = float(error.mean())
            tracking = mean <= 0.35 and yaw.mean() <= 0.6 and up.min() >= 0.85
            penalty = float(cost.mean())
        else:
            mean = penalty = 0.0
            tracking = False
        success = int(survival and t.tick >= _WINDOW and tracking)
        return {
            "success": success,
            "survival": survival,
            "error": mean,
            "energy": t.energy,
            "return": success + 0.25 * survival - 0.1 * penalty - 0.02 * t.count,
            "fall": t.fall,
            "onset": t.onset,
            "steps": t.tick * _SKIP,
            "tilt": math.acos(max(-1.0, t.min_cos)),
        }
