"""Render synchronized poses sampled from actual MuJoCo steps at 50 Hz."""

import json
import subprocess
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from liteworld.env.go2 import Go2
from liteworld.evaluation.closed import run
from liteworld.models.world import restore

W, H = 1320, 608
WHITE, MUTED, GOLD = "#EEF4FA", "#A9BCCF", "#F5BC63"
COLORS = ("#A4BFFF", "#50E5BA")


def font(size, bold=False):
    return ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)


def sequence(sim, model, cfg, case, seed):
    records = []
    for method in ["B0", "B3"]:
        poses = []
        row = run(sim, [model] if method == "B3" else [], cfg, method, case, seed, poses.append)
        path = Path(f"runs/final/episodes/{case}_{seed}_{method}.json")
        if path.exists():
            saved = json.loads(path.read_text())
            np.testing.assert_allclose(row["states"], saved["states"], atol=1e-6)
        records.append((row, poses))
    return records


def frames(records, case, seed):
    example = records[0][0]
    slope = example["start"][-1]
    m = mj.MjModel.from_xml_path("assets/flat.xml")
    m.geom_sameframe[m.geom("floor").id] = 0
    m.geom("floor").quat[:] = [np.cos(slope / 2), 0, -np.sin(slope / 2), 0]
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance = 118, -18, 1.95
    opts = mj.MjvOption()
    opts.geomgroup[0] = 0
    m.geom_group[m.geom("floor").id] = 1
    title = "In distribution" if case == "id" else "Out of distribution"
    heading = font(26, True)
    label = font(18, True)
    small = font(16)
    number = font(21)
    with mj.Renderer(m, height=360, width=640) as renderer:
        for i in range(1, 400, 2):
            image = Image.new("RGB", (W, H), "#0C1521")
            draw = ImageDraw.Draw(image)
            t = (i + 1) / 50
            j = i // 5
            ref = example["reference"][j]
            draw.text((16, 12), "LiteWorld", font=heading, fill=WHITE)
            draw.text((187, 18), f"Go2    /    {title}    /    seed {seed}", font=small, fill=MUTED)
            draw.text(
                (1302, 26), f"{t:04.2f} s    /    8.00 s", font=label, fill=WHITE, anchor="rm"
            )
            draw.line((16, 56, 1304, 56), fill="#34485D")
            for col, (row, poses) in enumerate(records):
                x = 16 + 648 * col
                color = COLORS[col]
                name = ["B0     Frozen policy", "B3     History-conditioned MPC"][col]
                draw.text((x, 68), name, font=label, fill=color)
                q = poses[min(i, len(poses) - 1)]
                d.qpos[:] = q
                mj.mj_forward(m, d)
                cam.lookat[:] = q[:3]
                cam.lookat[2] -= 0.06
                renderer.update_scene(d, camera=cam, scene_option=opts)
                image.paste(Image.fromarray(renderer.render()), (x, 99))
                if i >= len(poses):
                    draw.rectangle((x, 99, x + 640, 459), fill="#283846")
                    draw.text(
                        (x + 320, 279), "Fall  /  episode ended", anchor="mm", fill=GOLD, font=label
                    )
                ix = min((i + 1) // 5, row["steps"]) - 1
                vel = row["states"][ix] if ix >= 0 else [0.0, 0.0, 0.0]
                for k, axis in enumerate(["Forward", "Lateral", "Yaw"]):
                    pos = x + 211 * k
                    draw.text((pos, 471), axis, font=small, fill=MUTED)
                    draw.text((pos, 494), f"{vel[k]:+.2f}", font=number, fill=color)
                    draw.text((pos + 86, 494), f"/  {ref[k]:+.2f}", font=number, fill=WHITE)
            draw.line((16, 543, 1304, 543), fill="#34485D", width=4)
            draw.line((16, 543, 16 + 1288 * t / 8, 543), fill=COLORS[1], width=4)
            for tick, text in [(2, "Dynamics change"), (3.6, "Lateral push")]:
                x = 16 + 1288 * tick / 8
                draw.line((x, 532, x, 554), width=3, fill=GOLD)
                draw.text(
                    (x, 563), text, anchor="mt", font=small, fill=GOLD if t >= tick else MUTED
                )
            draw.text(
                (1302, 563),
                "Measured / target     ·     m/s, rad/s",
                anchor="rt",
                font=small,
                fill=MUTED,
            )
            if 3.6 < t <= 4.1:
                draw.text(
                    (16, 563), f"{example['force']:+.0f} N   ×   0.1 s", fill=GOLD, font=label
                )
            yield image


def video(cfg):
    start = time.monotonic()
    torch.set_num_threads(1)
    sim = Go2()
    model = restore("runs/full/ctx0.pt")
    path = Path("results/liteworld.mp4")
    process = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            "25",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for case in ("id", "shift"):
            for frame in frames(sequence(sim, model, cfg, case, 90000), case, 90000):
                process.stdin.write(frame.tobytes())
    finally:
        process.stdin.close()
        code = process.wait()
    if code:
        raise RuntimeError(f"ffmpeg exited {code}")
    print("Video seconds to render", time.monotonic() - start)
