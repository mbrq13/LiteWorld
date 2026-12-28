import mujoco as mj
import torch

from liteworld.cc.sim import _HOME, _template


class Warp:
    device = "cuda"

    def __init__(self, n):
        import mujoco_warp as mw
        import warp as wp

        self.wp = wp
        wp.set_device("cuda:0")
        torch.cuda.synchronize()
        torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream()))
        m = self.model = _template()
        d = mj.MjData(m)
        d.qpos[7:] = _HOME
        mj.mj_forward(m, d)
        model = mw.put_model(m)
        model.opt.graph_conditional = False
        data = mw.put_data(m, d, nworld=n, nconmax=32, njmax=128)
        self.keep = (model, data)
        self.q, self.v, self.warm, self.time, self.ctrl, self.force, self.torque = [
            wp.to_torch(getattr(data, k))
            for k in (
                "qpos",
                "qvel",
                "qacc_warmstart",
                "time",
                "ctrl",
                "xfrc_applied",
                "qfrc_actuator",
            )
        ]
        self.initial = self.q.clone()
        self.target = self.q[:, 7:].clone()
        self.gain = torch.ones_like(self.target)
        self.low = self.q[:, 2].clone()
        self.work = self.low.clone()
        mw.step(model, data)
        wp.synchronize()
        with wp.ScopedCapture(force_module_load=False) as capture:
            mw.step(model, data)
        self.graph = capture.graph
        self.q.copy_(self.initial)
        for a in (self.v, self.warm, self.time, self.force, self.ctrl):
            a.zero_()

    def advance(self, target, gain, push):
        self.force[:, self.model.body("base_link").id, :2] = push
        self.work.zero_()
        self.low.fill_(1.0)
        for _ in range(10):
            self.ctrl.copy_(gain * (20 * (target - self.q[:, 7:]) - 0.5 * self.v[:, 6:]))
            self.wp.capture_launch(self.graph)
            self.work.add_((self.torque[:, 6:] * self.v[:, 6:]).abs().sum(1) * 0.002)
            up = 1 - 2 * self.q[:, 4:6].square().sum(1)
            torch.minimum(self.low, torch.where(self.q[:, 2] < 0.16, 0.0, up), out=self.low)


class Native:
    device = "cpu"

    def __init__(self, n):
        m = self.model = _template()
        self.d = mj.MjData(m)
        self.q = torch.tensor(m.qpos0).repeat(n, 1)
        self.q[:, 7:] = torch.tensor(_HOME)
        self.v = torch.zeros(n, 18, dtype=torch.float64)
        self.warm = self.v.clone()
        self.time = torch.zeros(n, dtype=torch.float64)
        self.torque = self.v.clone()
        self.work = torch.zeros(n)
        self.low = self.work.clone()

    def advance(self, target, gain, push):
        m, d = self.model, self.d
        for i, (q, v, w, t, g, f) in enumerate(
            zip(
                self.q.numpy(),
                self.v.numpy(),
                self.warm.numpy(),
                target.numpy(),
                gain.numpy(),
                push.numpy(),
            )
        ):
            d.qpos[:], d.qvel[:], d.qacc_warmstart[:], d.time = q, v, w, float(self.time[i])
            d.xfrc_applied[m.body("base_link").id, :2] = f
            low, work = 1.0, 0.0
            for _ in range(10):
                d.ctrl[:] = g * (20 * (t - d.qpos[7:]) - 0.5 * d.qvel[6:])
                mj.mj_step(m, d)
                work += abs(d.qfrc_actuator[6:] * d.qvel[6:]).sum() * 0.002
                low = min(
                    low, 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2) if d.qpos[2] >= 0.16 else 0.0
                )
            q[:], v[:], w[:] = d.qpos, d.qvel, d.qacc_warmstart
            self.time[i], self.low[i], self.work[i] = d.time, low, float(work)
            self.torque[i].copy_(torch.from_numpy(d.qfrc_actuator))
