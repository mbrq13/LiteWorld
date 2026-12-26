"""Go2 at 500 Hz, CTS at 50 Hz, outer loop at 10 Hz."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import torch

from liteworld.controllers.base import HOME, LIMIT, ORDER, observation, policy

NOMINAL = (1.0, 0.0, 1.0, 1.0, 0.0)  # friction, kg added, inertia ratio, motor gain, slope rad
DT = 0.1


class Go2:
    def __init__(self):
        self.actor = policy()
        self.rot = np.empty((3, 3))
        self.compile(0.0)

    def compile(self, slope):
        # Compile the plane at its actual angle so static collision bounds agree.
        # Explicit body inertias allow visual-only meshes to be omitted here.
        self.slope = slope
        root = ET.parse("assets/go2.xml").getroot()
        root.remove(root.find("asset"))
        for body in root.iter("body"):
            for geom in body.findall("geom[@class='visual']"):
                body.remove(geom)
        ET.SubElement(
            root.find("worldbody"),
            "geom",
            name="floor",
            type="plane",
            size="0 0 0.05",
            euler=f"0 {-slope} 0",
        )
        self.decorate(root)
        m = self.m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        m.opt.timestep = 0.002
        assert [m.joint(i + 1).name for i in range(12)] == [x + "_joint" for x in ORDER]
        assert [m.actuator(i).name for i in range(12)] == ORDER
        assert np.array_equal(m.actuator_trnid[:, 0], np.arange(1, 13))
        self.d, self.scratch = mj.MjData(m), mj.MjData(m)
        self.mass, self.inertia = m.body_mass[1], m.body_inertia[1].copy()
        self.bound = m.jnt_actfrcrange[1:, 1].copy()

    def decorate(self, root):
        """Extension point for compiled course geometry and body-mounted sensors."""

    def set_physics(self, p):
        mu, load, inertia, self.gain, slope = p
        m = self.m
        m.body_mass[1] = self.mass + load
        m.body_inertia[1] = self.inertia * inertia * (1 + load / self.mass)
        # MuJoCo takes the maximum for equal-priority geom pairs.
        m.geom_friction[:, 0] = mu
        assert slope == self.slope
        self.normal = np.array([-np.sin(slope), 0, np.cos(slope)])
        mj.mj_setConst(m, self.scratch)
        mj.mj_forward(m, self.d)
        np.testing.assert_allclose(
            self.d.geom("floor").xmat.reshape(3, 3)[:, 2], self.normal, atol=1e-10
        )

    def reset(self, p=NOMINAL):
        if self.slope != p[-1]:
            self.compile(p[-1])
        d = self.d
        mj.mj_resetData(self.m, d)
        d.qpos[2] = 0.36
        d.qpos[7:] = HOME
        self.actor.reset()
        self.action = np.zeros(12, np.float32)
        self.set_physics(p)
        for _ in range(4):
            s, _, _ = self.step(np.zeros(3))
        return s

    def fallen(self):
        return self.rot[2, 2] < 0.55 or self.d.qpos[:3] @ self.normal < 0.145

    @torch.inference_mode()
    def step(self, command, force=0.0, capture=None):
        if np.any(np.abs(command) > LIMIT + 1e-6):
            raise ValueError("Out-of-bounds command")
        m, d = self.m, self.d
        q, v = d.qpos, d.qvel
        d.xfrc_applied[1, 1] = force
        actions = np.empty((5, 12), np.float32)
        torque = np.empty((50, 12), np.float32)
        vel = np.empty((5, 3))
        observe = getattr(self, "observe_contact", None)
        for i in range(5):
            mj.mju_quat2Mat(self.rot.ravel(), q[3:7])
            obs = observation(q, v, self.rot, command, self.action)
            self.action = self.actor(torch.from_numpy(obs)[None])[0].numpy()
            actions[i] = self.action
            target = HOME + 0.25 * self.action
            if getattr(self, "target_residual", None) is not None:
                target = target + self.target_residual()
            for j in range(10):
                tau = 20 * (target - q[7:]) - 0.5 * v[6:]
                d.ctrl[:] = np.minimum(np.maximum(tau, -self.bound), self.bound) * self.gain
                mj.mj_step(m, d)
                if observe is not None and d.ncon:
                    observe(d)
                torque[10 * i + j] = d.qfrc_actuator[6:]
            mj.mju_quat2Mat(self.rot.ravel(), q[3:7])
            vel[i, :2] = (self.rot.T @ v[:3])[:2]
            vel[i, 2] = v[5]
            if capture is not None:
                capture(q.copy())
        # Averaged planar tracking channels, terminal tilt, rates, clearance, heave.
        s = np.concatenate(
            (vel.mean(0), -self.rot[2, :2], v[3:5], [q[:3] @ self.normal, self.rot[:, 2] @ v[:3]])
        )
        return s.astype(np.float32), actions, torque
