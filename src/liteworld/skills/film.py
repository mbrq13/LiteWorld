"""Render only simulator qpos, without interpolation."""

import json
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from liteworld.skills.physical import DATA, OUT, course
from liteworld.v2.video import BG, CYAN, FG, GOLD, font, visual_model


def frames(c, traces, names, title):
    m = visual_model(c)
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance = 125, -22, 2.1
    opt = mj.MjvOption()
    opt.geomgroup[0] = 0
    opt.geomgroup[3:5] = 1
    with mj.Renderer(m, height=348, width=600) as renderer:
        for i in range(60):
            canvas = Image.new("RGB", (1280, 600), BG)
            draw = ImageDraw.Draw(canvas)
            draw.text((26, 18), title, font=font(24, True), fill=FG)
            draw.text((1250, 20), f"{(i + 1) / 10:.1f} s", anchor="ra", font=font(22), fill=FG)
            for j, ((q, rows), name) in enumerate(zip(traces, names)):
                x = 26 + 630 * j
                r = rows[i]
                d.qpos[:] = q[i]
                mj.mj_forward(m, d)
                cam.lookat[:] = d.qpos[:3] + [0.26, 0, 0.04]
                renderer.update_scene(d, cam, scene_option=opt)
                canvas.paste(Image.fromarray(renderer.render()), (x, 101))
                draw.text((x, 62), name, font=font(20, True), fill=[CYAN, GOLD][j])
                label = (
                    " / ".join(k for k in ("low", "tip", "limb", "body", "barrier") if r[k])
                    or "clear"
                )
                draw.text(
                    (x, 460),
                    f"Height {r['height']:.3f} m     Foot support {r['support']:.0%}     x {r['x']:.2f} m",
                    font=font(18),
                    fill=FG,
                )
                draw.text(
                    (x, 495), label, font=font(20, True), fill=GOLD if label != "clear" else CYAN
                )
                if "option" in r:
                    draw.text(
                        (x, 534),
                        f"Skill {r['option']}    Risk {r['risk']:.2f}    Gain {r['gain']:+.2f}"
                        if j
                        else "Nominal planner    /    no recovery supervisor",
                        font=font(18),
                        fill=FG,
                    )
            draw.rectangle((26, 578, 26 + 1228 * (i + 1) / 60, 582), fill=CYAN)
            yield canvas


def encode(path, clips):
    with subprocess.Popen(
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
            "1280x600",
            "-r",
            "10",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-movflags",
            "faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    ) as p:
        for clip in clips:
            for frame in clip:
                p.stdin.write(frame.tobytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError("encoding failed")


def historical():
    def old(k, a, b):
        records = []
        for t in (a, b):
            with np.load(DATA / "audit" / f"{k}_{t}.npz") as f:
                records.append((f["q"], json.loads(str(f["trace"]))))
        return frames(
            course(k),
            records,
            [f"Nominal from tick {t}" for t in (a, b)],
            f"Historical replay    /    {k}    /    {course(k).kind}",
        )

    encode(OUT / "history.mp4", [old(730021, 20, 22), old(730001, 28, 42)])


def comparison():
    from liteworld.skills.run import episode, record, scenario

    def clip(kind):
        k = 1050000
        c = scenario(k, kind)
        traces = []
        for m in ("Guard", "viable"):
            job = ("cts150", k, kind, m, 131 if m == "viable" else 0)
            saved = json.loads(record(job).read_text())
            cap = []
            row = episode(job, cap)
            for key in [
                "success",
                "fall",
                "tracking",
                "work",
                "invalid",
                "body",
                "effective_m",
                "switches",
            ]:
                np.testing.assert_allclose(saved[key], row[key], atol=1.0e-7)
            if len(cap) < 60:
                q, r = cap[-1]
                cap.extend([(q, dict(r, option="censored"))] * (60 - len(cap)))
            traces.append(tuple(zip(*cap)))
        return frames(
            c,
            traces,
            ["Guard", "Guard + predicted recovery"],
            f"LiteWorld    /    {kind}    /    {k}    /    target {c.speed:.2f} m/s",
        )

    encode(OUT / "comparison.mp4", [clip("mixed"), clip("traction")])
