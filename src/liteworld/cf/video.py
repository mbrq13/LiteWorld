"""Replay the two prespecified follow-up pairs and verify saved trial scores."""

import json
import subprocess

import mujoco as mj
import numpy as np
import torch
from PIL import Image, ImageDraw

from liteworld.cf.trials import OUT, RUN, task, trial, write
from liteworld.v2.video import BG, CYAN, FG, GOLD, MUTED, font, visual_model


def clip(kind, seed):
    c = task(kind, seed)
    model = visual_model(c)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance = 119, -25, 2.5
    opt = mj.MjvOption()
    opt.geomgroup[0] = 0
    opt.geomgroup[3:5] = 1
    d = mj.MjData(model)
    data = []
    weight = json.loads((OUT / "inside_choice.json").read_text())["weight"]
    for m in ("cem_ordinary", "cem_direct"):
        buf = []
        job = ("cts150", kind, seed, m, 131, weight)
        saved = json.loads((RUN / "inside" / ("_".join(map(str, job)) + ".json")).read_text())
        r = trial(job, buf)
        for key in ["x_m", "tracking", "work_J", "success", "collision", "fall", "intervention"]:
            np.testing.assert_allclose(r[key], saved[key], atol=1e-7)
        data.append((r, buf))
    title, label, small = font(25, True), font(19, True), font(17)
    with mj.Renderer(model, height=330, width=610) as renderer:
        for i in range(1, 300, 2):
            im = Image.new("RGB", (1280, 720), BG)
            draw = ImageDraw.Draw(im)
            draw.text((25, 17), "LiteWorld    /    Matched command planning", font=title, fill=FG)
            name = "Rough ground + barrier" if kind == "mixed" else "Reduced motor gain"
            draw.text(
                (1254, 34),
                f"{name}     ·     Seed {seed}     ·     Target {c.speed:.2f} m/s",
                font=small,
                anchor="rm",
                fill=MUTED,
            )
            for j, (r, buf) in enumerate(data):
                x = 22 + 630 * j
                color = [GOLD, CYAN][j]
                draw.text(
                    (x, 66), ["Conventional risk", "Counterfactual risk"][j], font=label, fill=color
                )
                idx = min(i // 5, len(buf) - 1)
                q, img, u, risk, s, e, base = buf[idx]
                ended = i // 5 >= len(buf)
                d.qpos[:] = q[-1 if ended else i % 5]
                mj.mj_forward(model, d)
                cam.lookat[:] = d.qpos[:3] + [0.3, 0, -0.05]
                renderer.update_scene(d, camera=cam, scene_option=opt)
                im.paste(Image.fromarray(renderer.render()), (x, 100))
                status = (
                    "FALL"
                    if ended or (e[1] and i % 5 == 4)
                    else "CONTACT"
                    if any(b[5][2] for b in buf[: idx + 1])
                    else "RUNNING"
                )
                if i == 299 and status == "RUNNING":
                    status = "SUCCESS" if r["success"] else "TIMEOUT"
                draw.text((x + 605, 77), status, font=small, anchor="rm", fill=FG)
                draw.text((x, 444), f"Position {d.qpos[0]:.2f} / 4.10 m", font=small, fill=FG)
                draw.text(
                    (x + 603, 454),
                    f"Command   {u[0]:+.2f}    {u[1]:+.2f}    {u[2]:+.2f}",
                    font=small,
                    anchor="rm",
                    fill=FG,
                )
                im.paste(Image.fromarray(img).resize((146, 146)), (x, 485))
                draw.text((x + 170, 485), "Selected plan    /    Next 0.6 s", font=label, fill=FG)
                for k, p in enumerate(risk):
                    y = 531 + k * 38
                    draw.text(
                        (x + 170, y),
                        ["Instability", "Fall", "Contact"][k],
                        anchor="lm",
                        font=small,
                        fill=MUTED,
                    )
                    draw.rectangle((x + 278, y - 4, x + 523, y + 4), fill="#334659")
                    draw.rectangle((x + 278, y - 4, x + 278 + 245 * p, y + 4), fill=color)
                    draw.text((x + 602, y), f"{p:.1%}", font=small, fill=FG, anchor="rm")
            draw.line((22, 658, 1258, 658), fill="#334659", width=4)
            draw.line((22, 658, 22 + 1236 * (i + 1) / 300, 658), fill=CYAN, width=4)
            for t, txt in [(1.6, "Dynamics change"), (3.4, "Lateral push")]:
                z = 22 + 1236 * t / 6
                draw.line((z, 649, z, 667), fill=GOLD, width=3)
                draw.text((z, 675), txt, font=small, anchor="mt", fill=MUTED)
            draw.text((1250, 685), f"{(i + 1) / 50:.2f} / 6.00 s", font=label, anchor="rm", fill=FG)
            yield im


def video():
    torch.set_num_threads(1)
    tmp = RUN / "replay.mp4"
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
            "1280x720",
            "-r",
            "25",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp),
        ],
        stdin=subprocess.PIPE,
    ) as proc:
        for kind, seed in [("mixed", 850000), ("weak", 850001)]:
            for im in clip(kind, seed):
                proc.stdin.write(im.tobytes())
    if proc.returncode:
        raise RuntimeError("encoder")
    meta = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=duration,codec_name,width,height,nb_frames",
                "-of",
                "json",
                str(tmp),
            ]
        )
    )
    assert int(meta["streams"][0]["nb_frames"]) == 300
    tmp.replace(OUT / "comparison.mp4")
    write(OUT / "video.json", meta)
