"""Compiled courses and an optical-axis depth camera on the Go2 trunk."""

import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from functools import lru_cache

import mujoco as mj
import numpy as np

from liteworld.env.go2 import NOMINAL, Go2

END = 60
CHANGE = 16
PUSH = 34
FOV = 80
FAR = 4.0
GOAL = 4.1


@dataclass
class Course:
    seed: int
    kind: str
    speed: float
    physics: tuple
    push: float
    boxes: list
    change: int = CHANGE
    impact: int = PUSH

    def record(self):
        return asdict(self)


def course(seed, kind="explore"):
    """Each box is (center x,y,z, half-extents x,y,z, y rotation, is barrier)."""
    r = np.random.default_rng(seed)
    speed = r.uniform(0.85, 1.1)
    training = kind == "explore"
    if training:
        kind = r.choice(
            ["barrier", "rough", "ramp", "support", "mixed"], p=[0.30, 0.14, 0.15, 0.19, 0.22]
        )
    severe = kind in ("support", "mixed")
    boxes = []
    if kind in ("barrier", "mixed"):
        x = r.uniform(1.65, 3.15)
        w = r.uniform(0.13, 0.29) if training else r.uniform(0.20, 0.32)
        y = r.uniform(-0.48, 0.48) if training else r.uniform(-0.33, 0.33)
        boxes.append((x, y, 0.285, 0.115, w, 0.285, 0, 1))
    if kind in ("rough", "mixed"):
        for i in range(6):
            x = 0.92 + i * 0.59
            h = r.uniform(0.018, 0.062) if training else r.uniform(0.035, 0.078)
            boxes.append(
                (x, r.uniform(-0.45, 0.45), h / 2, 0.15, r.uniform(0.48, 1.35), h / 2, 0, 0)
            )
    if kind == "ramp":
        a = r.uniform(0.04, 0.14) if training else r.uniform(0.15, 0.19)
        # Top of a rotated slab goes from x=1 to x=4.
        boxes.extend(
            [
                (
                    2.5 + 0.10 * np.sin(a),
                    0,
                    1.5 * np.tan(a) - 0.10 * np.cos(a),
                    1.5 / np.cos(a),
                    4,
                    0.10,
                    -a,
                    0,
                ),
                (6.5, 0, 3 * np.tan(a) - 0.1, 2.5, 4, 0.1, 0, 0),
            ]
        )
    if training:
        hard = severe or r.random() < 0.2
        mu = r.uniform(0.145, 0.45) if hard else r.uniform(0.38, 1.12)
        kg = r.uniform(2.0, 4.3) if hard else r.uniform(0.0, 2.5)
        gain = r.uniform(0.52, 0.81) if hard else r.uniform(0.76, 1.0)
        force = r.uniform(55, 200) if hard else r.uniform(0, 105)
    elif kind == "traction":
        mu, kg, gain, force = (
            r.uniform(0.14, 0.285),
            r.uniform(3.3, 4.55),
            r.uniform(0.68, 0.86),
            r.uniform(95, 180),
        )
    elif kind == "support":
        mu, kg, gain, force = (
            r.uniform(0.12, 0.22),
            r.uniform(3.8, 4.6),
            r.uniform(0.59, 0.77),
            r.uniform(130, 200),
        )
    elif kind == "mixed":
        mu, kg, gain, force = (
            r.uniform(0.18, 0.33),
            r.uniform(3.1, 4.4),
            r.uniform(0.64, 0.83),
            r.uniform(100, 160),
        )
    elif kind in ("barrier", "ramp", "rough", "id"):
        mu, kg, gain, force = (
            r.uniform(0.36, 0.92),
            r.uniform(0.8, 2.6),
            r.uniform(0.76, 0.99),
            r.uniform(35, 98),
        )
    else:
        raise KeyError(kind)
    p = (mu, kg, r.uniform(0.85, 1.35), gain, 0.0)
    return Course(
        seed,
        kind,
        speed,
        p,
        r.choice([-1, 1]) * force,
        boxes,
        int(r.integers(10, 23)) if training else CHANGE,
        int(r.integers(27, 45)) if training else PUSH,
    )


def decorate(root, task):
    world = root.find("worldbody")
    floor = world.find("geom[@name='floor']")
    floor.set("group", "3")
    ET.SubElement(
        world.find("body[@name='base']"),
        "camera",
        name="ego",
        pos=".31 0 .045",
        xyaxes="0 -1 0 .37460659 0 .92718385",
        fovy=str(FOV),
    )
    for i, (x, y, z, a, b, c, angle, barrier) in enumerate(task.boxes):
        ET.SubElement(
            world,
            "geom",
            name=f"piece{i}",
            type="box",
            size=f"{a} {b} {c}",
            pos=f"{x} {y} {z}",
            euler=f"0 {angle} 0",
            group="4" if barrier else "3",
            rgba=".91 .38 .12 1" if barrier else ".35 .50 .61 1",
        )


@lru_cache(None)
def rays(res):
    u = (2 * (np.arange(res) + 0.5) / res - 1) * np.tan(np.radians(FOV / 2))
    x, y = np.meshgrid(u, -u)
    xyz = np.stack((x, y, -np.ones_like(x)), -1).reshape(-1, 3)
    norm = np.linalg.norm(xyz, axis=1)
    return xyz / norm[:, None], norm


class CourseSim(Go2):
    def __init__(self):
        self.task = None
        super().__init__()

    def decorate(self, root):
        if self.task:
            decorate(root, self.task)

    def begin(self, task):
        self.task = task
        self.compile(0.0)
        self.barrier = next(
            (self.m.geom(f"piece{i}").id for i, b in enumerate(task.boxes) if b[-1]), -1
        )
        self.hit = False
        return self.reset(NOMINAL)

    def observe_contact(self, d):
        if self.barrier >= 0 and (d.contact.geom == self.barrier).any():
            self.hit = True

    def depth(self, res=64):
        # Refresh kinematics after integration. Exclude robot geoms (groups 0,2).
        mj.mj_fwdPosition(self.m, self.d)
        cam = self.d.cam("ego")
        dirs, norm = rays(res)
        world = dirs @ cam.xmat.reshape(3, 3).T
        dist = np.empty(len(dirs))
        ids = np.empty(len(dirs), np.int32)
        mj.mj_multiRay(
            self.m,
            self.d,
            cam.xpos,
            world.ravel(),
            np.array([0, 0, 0, 1, 1, 0], np.uint8),
            True,
            -1,
            ids,
            dist,
            len(dirs),
            8.0,
        )
        z = np.where(dist < 0, FAR, dist / norm)
        return np.round(z.clip(0, FAR) * 255 / FAR).astype(np.uint8).reshape(res, res)

    def step(self, *args, **kwargs):
        self.hit = False
        s, a, tau = super().step(*args, **kwargs)
        # Ideal downward range excludes barriers and the robot.
        self.height = mj.mj_ray(
            self.m,
            self.d,
            self.d.qpos[:3],
            np.array([0.0, 0.0, -1.0]),
            np.array([0, 0, 0, 1, 0, 0], np.uint8),
            True,
            -1,
            np.empty(1, np.int32),
        )
        s[7] = self.height
        return s, a, tau

    def fallen(self):
        return self.rot[2, 2] < 0.55 or self.height < 0.145

    def advance(self, t, u, capture=None):
        if t == self.task.change:
            self.set_physics(self.task.physics)
        s, a, tau = self.step(u, self.task.push if t == self.task.impact else 0.0, capture)
        unstable = self.height < 0.225 or self.rot[2, 2] < 0.9 or np.linalg.norm(s[5:7]) > 3.0
        return s, a, tau, np.array([unstable, self.fallen(), self.hit], bool)
