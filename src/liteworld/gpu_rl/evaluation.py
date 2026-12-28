"""Matched, fresh native episodes. No historical evaluation keys."""

import subprocess
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from liteworld.campaign.watchdog import persist
from liteworld.cc.sim import _feedback, _template

from .env import Env
from .train import PPO, load


@torch.no_grad()
def episode(name, net=None, heuristic=False):
    n = 25
    e = Env(n, "native", name)
    e.speed.copy_(torch.tensor([0.57, 0.79, 0.93, 1.02, 0.97]).repeat_interleave(5))
    e.group.copy_(e.rows % 5)
    e.leg.copy_((e.rows // 5) % 4)
    e.onset.fill_(53)
    e.sign.copy_(1 - 2 * ((e.rows // 5) % 2))
    e.level = torch.where(e.rows >= 20, 1.48, 1.0)
    frames = []
    times = []
    for _ in range(150):
        start = time.perf_counter_ns()
        obs = e.observe()
        u = net.policy(obs) if net else torch.zeros_like(e.delta)
        if heuristic:
            u = torch.tensor(np.stack([_feedback(o, "level") for o in obs.numpy()])) * 10
            u = u.clamp(-1, 1)
        times.append((time.perf_counter_ns() - start) / 1000)
        _, fall, _ = e.step(u)
        frames.append(
            torch.cat(
                (
                    e.p.q,
                    e.p.v[:, :1],
                    e.error[:, None],
                    fall[:, None],
                    e.p.work[:, None],
                    e.p.torque[:, 6:].abs().mean(1, keepdim=True),
                    e.p.low[:, None],
                    (u.abs() > 0.95).float().mean(1, keepdim=True),
                    e.success[:, None],
                    e.p.v[:, 5:6].abs(),
                ),
                1,
            ).numpy()
        )
    a = np.stack(frames)
    data = []
    for j, row in enumerate(a.transpose(1, 0, 2)):
        fallen = bool(row[:, 21].any())
        recovered = bool(row[-1, 26]) and not fallen
        stable = next(
            (
                i
                for i in range(120, 151)
                if row[i - 25 : i, 20].mean() <= 0.35
                and row[i - 25 : i, 24].min() >= 0.85
                and row[i - 25 : i, 27].mean() <= 0.6
            ),
            None,
        )
        data.append(
            dict(
                stress=j >= 20,
                condition=["nominal", "push", "power", "leg", "combined"][j % 5],
                speed=float(e.speed[j]),
                ood=j >= 10,
                success=recovered,
                fall=fallen,
                distance=float(row[-1, 0]),
                tracking=float(row[:, 20].mean()),
                energy=float(row[:, 22].sum()),
                torque=float(row[:, 23].mean()),
                min_up=float(row[:, 24].min()),
                saturation=float(row[:, 25].mean()),
                settling_s=(stable - 95) * 0.02 if stable and recovered else None,
            )
        )
    return a, dict(
        cases=data,
        batch_us_p50_p95_p99=np.percentile(times[10:], [50, 95, 99]).tolist(),
        success=sum(v["success"] for v in data),
        falls=sum(v["fall"] for v in data),
        tracking=np.mean([v["tracking"] for v in data]),
    )


def evaluate(run, video):
    torch.set_num_threads(1)
    root = Path("runs/gpu_rl") / run
    dst = Path("results/gpu_rl") / run
    dst.mkdir(parents=True, exist_ok=True)
    traces = {}
    stats = {}
    for label in (
        ["cts", "start", "middle", "latest"]
        if video
        else ["cts", "moe", "level", "start", "middle", "latest", "best"]
    ):
        net = None
        name = "moe" if label == "moe" else "cts"
        steps = 0
        if label not in ("cts", "moe", "level"):
            ck = load(root / (label + ".pt"))
            net = PPO().eval()
            net.load_state_dict(ck["net"])
            name = ck["cfg"]["name"]
            steps = ck["steps"]
        traces[label], stats[label] = episode(name, net, label == "level")
        stats[label]["steps"] = steps
        print(
            label,
            steps,
            stats[label]["success"],
            stats[label]["falls"],
            stats[label]["tracking"],
            flush=True,
        )
    if video:
        film(traces, stats, run)
    else:
        persist(dst / "native.json", stats)


def film(traces, stats, run):
    from PIL import Image, ImageDraw, ImageFont

    m = _template()
    d = mj.MjData(m)
    m.vis.global_.offwidth = 640
    m.vis.global_.offheight = 320
    cam = mj.MjvCamera()
    cam.distance = 1.45
    cam.elevation = -15
    cam.azimuth = 120
    def font(n):
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", n)
    title, body = font(24), font(17)
    path = Path("media") / ("go2-" + run + ".mp4")
    tmp = path.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x800",
        "-r",
        "25",
        "-i",
        "-",
        "-threads",
        "2",
        "-vcodec",
        "libx264",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    with mj.Renderer(m, 320, 640) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for j, scenario in [(6, "Lateral push"), (7, "Power loss"), (24, "Combined stress")]:
            for t in range(1, 150, 2):
                canvas = Image.new("RGB", (1280, 800), "#0c1724")
                draw = ImageDraw.Draw(canvas)
                draw.text(
                    (20, 15),
                    "LITEWORLD    /    Go2     +     Residual PPO",
                    font=title,
                    fill="white",
                )
                draw.text(
                    (740, 20),
                    f"{scenario}     {t * 0.02:04.2f} s     target {stats['cts']['cases'][j]['speed']:.2f} m/s",
                    font=body,
                    fill="#71e8cf",
                )
                for i, (label, a) in enumerate(traces.items()):
                    x, y = (i % 2) * 640, 58 + (i // 2) * 368
                    row = a[t, j]
                    d.qpos[:] = row[:19]
                    mj.mj_forward(m, d)
                    cam.lookat[:] = [row[0], row[1], 0.24]
                    renderer.update_scene(d, camera=cam)
                    canvas.paste(Image.fromarray(renderer.render()), (x, y + 38))
                    left = "CTS100" if not i else f"{label.upper()}   /   {stats[label]['steps']:,}"
                    lost = a[: t + 1, j, 21].any()
                    state = (
                        "FALL"
                        if lost
                        else "LOAD"
                        if 53 <= t < (61 if j == 6 else 95)
                        else "TRACK"
                        if row[20] < 0.35
                        else "OFF TARGET"
                    )
                    draw.text((x + 16, y + 7), left, font=body, fill="white")
                    draw.text(
                        (x + 335, y + 7),
                        f"{row[19]:+.2f} m/s      {state}",
                        font=body,
                        fill="#ffad75" if lost or state == "LOAD" else "#71e8cf",
                    )
                enc.stdin.write(canvas.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg failed")
    tmp.replace(path)
