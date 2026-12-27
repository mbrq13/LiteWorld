"""Local Go2 backend microbenchmark. Run from the repo root, see docs/research/BACKENDS.md."""

import argparse
import fcntl
import hashlib
import json
import multiprocessing
import os
import statistics
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

SPEC = mj.mjtState.mjSTATE_FULLPHYSICS
STEPS = 50
LOCK = Path("/home/mbrq/Personal/LiteWorld/.cache/cc/gpu.lock")


def report(**fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def reference(path):
    """Record the actual substep torques of two continuations from the same prefix."""
    import torch

    from liteworld.cc.sim import ACTIONS, Sim

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sim = Sim("cts")
    sim.reset("impulse", 8, 900_000_000)
    sim.run(85)
    snap = sim.snapshot()
    m, d = sim.model, sim.data
    initial = np.empty(mj.mj_stateSize(m, SPEC))
    mj.mj_getState(m, d, initial, SPEC)
    warm = d.qacc_warmstart.copy()
    controls, ends = [], []
    for name in ("noop", "extend"):
        sim.restore(snap)
        recorded = []
        # Euler calls the control callback once per step, then Sim.run calls mj_forward.
        mj.set_mjcb_control(lambda model, data: recorded.append(data.ctrl.copy()))
        try:
            sim.run(85 + STEPS // 10, ACTIONS.index(name))
        finally:
            mj.set_mjcb_control(None)
        if len(recorded) != STEPS + 1:
            raise ValueError("Unexpected callback count")
        controls.append(recorded[:-1])
        ends.append(np.r_[d.qpos, d.qvel])
    ctrl = np.array(controls)
    states, _ = scalar(m, initial, warm, ctrl)
    np.testing.assert_array_equal(states[:, -1, 1:], ends)
    if np.array_equal(ends[0], ends[1]):
        raise ValueError("Branches must differ")
    with path.open("xb") as f:
        np.savez(f, initial=initial, warm=warm, ctrl=ctrl, states=states)


def scalar(m, initial, warm, ctrl):
    d = mj.MjData(m)
    states = np.empty((*ctrl.shape[:2], initial.size))
    sensors = np.empty((*ctrl.shape[:2], m.nsensordata))
    for i, trajectory in enumerate(ctrl):
        mj.mj_resetData(m, d)
        mj.mj_setState(m, d, initial, SPEC)
        d.qacc_warmstart[:] = warm
        for j, u in enumerate(trajectory):
            d.ctrl[:] = u
            mj.mj_step(m, d)
            mj.mj_getState(m, d, states[i, j], SPEC)
            sensors[i, j] = d.sensordata
    return states, sensors


def inputs(path, worlds):
    with np.load(path) as data:
        return data["initial"], data["warm"], np.tile(data["ctrl"], (worlds // 2, 1, 1))


def measure(label, worlds, repeat, run):
    times = []
    for _ in range(repeat):
        start = perf_counter()
        run()
        times.append(perf_counter() - start)
    report(
        backend=label,
        worlds=worlds,
        seconds=times,
        steps_per_second=worlds * STEPS / statistics.median(times),
    )


@lru_cache(maxsize=1)
def simulator():
    from liteworld.cc.sim import _template

    m = _template()
    return m, mj.MjData(m)


def batch(initial, warm, ctrl):
    from mujoco.rollout import rollout

    m, d = simulator()
    return rollout(m, d, initial, ctrl, initial_warmstart=warm)


def worker(args):
    m, _ = simulator()
    initial, warm, ctrl = inputs(args.trace, args.worlds)
    expected, sensors = scalar(m, initial, warm, ctrl)
    with np.load(args.trace) as data:
        np.testing.assert_array_equal(expected, np.tile(data["states"], (args.worlds // 2, 1, 1)))

    states, readings = batch(initial, warm, ctrl)
    np.testing.assert_array_equal(states, expected)
    np.testing.assert_array_equal(readings, sensors)
    measure("scalar", args.worlds, args.repeat, lambda: scalar(m, initial, warm, ctrl))
    measure("rollout", args.worlds, args.repeat, lambda: batch(initial, warm, ctrl))
    return hashlib.sha256(states.tobytes()).hexdigest()


def cpu(args):
    reference(args.trace)
    # Keep a single simulation worker. Parent blocks while the child runs.
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        digest = pool.apply(worker, (args,))
        payload = inputs(args.trace, args.worlds)
        states, _ = pool.apply(batch, payload)
        if hashlib.sha256(states.tobytes()).hexdigest() != digest:
            raise ValueError("Child result changed")
        measure("spawn_1_with_ipc", args.worlds, args.repeat, lambda: pool.apply(batch, payload))
    report(state_sha256=digest)


def paired_check(args, q, v):
    """Measure drift from CPU at each sample and the bias in the intervention effect."""
    with np.load(args.trace) as data:
        expected = np.tile(data["states"], (args.worlds // 2, 1, 1))
    for arr in (q, v):
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite state")
    dq = q - expected[:, :, 1:20]
    dv = v - expected[:, :, 20:]
    report(
        max_abs_qpos=float(np.abs(dq).max()),
        max_abs_qvel=float(np.abs(dv).max()),
        max_base_m=float(np.linalg.norm(dq[:, :, :3], axis=-1).max()),
        delta_z_cpu_m=float(expected[1, -1, 3] - expected[0, -1, 3]),
        delta_z_backend_m=float(q[1, -1, 2] - q[0, -1, 2]),
        max_delta_z_error_m=float(np.abs(dq[1::2, :, 2] - dq[::2, :, 2]).max()),
    )


def newton_smoke(wp):
    import newton

    b = newton.ModelBuilder()
    b.add_particle(pos=wp.vec3(0.0, 0.0, 1.0), vel=wp.vec3(), mass=1.0)
    m = b.finalize()
    x, y = m.state(), m.state()
    newton.solvers.SolverSemiImplicit(m).step(x, y, m.control(), None, 0.002)
    z = float(y.particle_q.numpy()[0, 2])
    np.testing.assert_allclose(z, 1 - 9.81 * 0.002**2, atol=1e-7)
    report(newton=version("newton"), particle_z_m=z)


def start_state(args):
    from liteworld.cc.sim import _template

    m = _template()
    d = mj.MjData(m)
    initial, warm, ctrl = inputs(args.trace, args.worlds)
    mj.mj_setState(m, d, initial, SPEC)
    d.qacc_warmstart[:] = warm
    return m, d, np.ascontiguousarray(ctrl.transpose(1, 0, 2), dtype=np.float32)


def warp(args):
    import mujoco_warp as mw
    import warp as wp

    wp.set_device("cuda:0")
    report(
        warp=version("warp-lang"),
        mujoco_warp=version("mujoco-warp"),
        device=wp.get_device().name,
        conditional=wp.is_conditional_graph_supported(),
    )
    newton_smoke(wp)
    m, d, ctrl = start_state(args)
    model = mw.put_model(m)
    model.opt.graph_conditional = False
    data = mw.put_data(m, d, nworld=args.worlds, nconmax=32, njmax=128)
    initial = [(a, wp.clone(a)) for a in (data.qpos, data.qvel, data.qacc_warmstart, data.time)]
    controls = [wp.array(u, dtype=float) for u in ctrl]
    q = wp.empty((STEPS, args.worlds, m.nq), dtype=float)
    v = wp.empty((STEPS, args.worlds, m.nv), dtype=float)
    start = perf_counter()
    mw.step(model, data)
    wp.synchronize()
    with wp.ScopedCapture(force_module_load=False) as capture:
        mw.step(model, data)

    def run():
        for dest, source in initial:
            wp.copy(dest, source)
        for j, u in enumerate(controls):
            wp.copy(data.ctrl, u)
            wp.capture_launch(capture.graph)
            wp.copy(q[j], data.qpos)
            wp.copy(v[j], data.qvel)
        wp.synchronize()

    run()
    report(first_seconds=perf_counter() - start)
    measure("mujoco_warp", args.worlds, args.repeat, run)
    paired_check(args, q.numpy().transpose(1, 0, 2), v.numpy().transpose(1, 0, 2))


def mjx(args):
    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    import jax
    import jax.numpy as jnp
    from mujoco import mjx

    dev = jax.devices()[0]
    report(
        jax=version("jax"),
        mjx=version("mujoco-mjx"),
        device=dev.device_kind,
        jit_sum=float(jax.jit(lambda x: x.sum())(jnp.arange(10))),
    )
    m, d, ctrl = start_state(args)
    try:
        model = mjx.put_model(m)
    except NotImplementedError as exc:
        # Keep all Go2 contact pairs intact. Test the runtime separately.
        report(go2_supported=False, reason=str(exc))
        sphere = mj.MjModel.from_xml_string(
            '<mujoco><worldbody><geom type="plane" size="1 1 .1"/>'
            '<body pos="0 0 .07"><freejoint/><geom type="sphere" size=".05"/>'
            "</body></worldbody></mujoco>"
        )
        host = mj.MjData(sphere)
        gpu = mjx.put_model(sphere)
        initial = mjx.make_data(gpu)
        drop = jax.jit(
            lambda state: jax.lax.fori_loop(0, STEPS, lambda i, x: mjx.step(gpu, x), state)
        )
        z = float(drop(initial).qpos[2])
        mj.mj_step(sphere, host, nstep=STEPS)
        report(sphere_mjx_m=z, sphere_cpu_m=float(host.qpos[2]))
        np.testing.assert_allclose(z, host.qpos[2], atol=1e-5)
        return
    initial = mjx.put_data(m, d)
    controls = jnp.asarray(ctrl)

    def step(state, u):
        next_state = mjx.step(model, state.replace(ctrl=u))
        return next_state, (next_state.qpos, next_state.qvel)

    def one(trajectory):
        return jax.lax.scan(step, initial, trajectory)[1]

    batch = jax.jit(jax.vmap(one, in_axes=1))

    def run():
        return jax.block_until_ready(batch(controls))

    start = perf_counter()
    q, v = run()
    report(first_seconds=perf_counter() - start)
    measure("mjx", args.worlds, args.repeat, run)
    paired_check(args, np.asarray(q), np.asarray(v))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("cpu", "warp", "mjx"))
    parser.add_argument("trace", type=Path)
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--lock", type=Path, default=LOCK)
    args = parser.parse_args()
    if args.worlds < 2 or args.worlds % 2 or args.repeat < 1:
        parser.error("Use a positive even world count and at least one repeat")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    report(mujoco=mj.__version__, numpy=np.__version__, cpu=list(os.sched_getaffinity(0)))
    if args.backend == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        cpu(args)
    else:
        with args.lock.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.exit(75, "GPU lock busy\n")
            if args.backend == "warp":
                warp(args)
            else:
                mjx(args)


if __name__ == "__main__":
    main()
