"""Synchronized MuJoCo playback with live depth, calibrated hazards and CEM path."""

import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from PIL import Image, ImageDraw

from liteworld.evaluation.video import font
from liteworld.v2.control import metric, trial
from liteworld.v2.course import END, course, decorate
from liteworld.v2.data import OUT, RUN, write

W, H = 1280, 768
FG = "#F4F7FB"
MUTED = "#A8BCD3"
CYAN = "#55E4C3"
GOLD = "#FFB869"
BG = "#0B1522"


def visual_model(task):
    root = ET.parse("assets/go2.xml").getroot()
    root.find("compiler").set("meshdir", str(Path("assets/assets").resolve()))
    scene = ET.parse("assets/flat.xml").getroot()
    root.append(scene.find("visual"))
    root.find("asset").extend(scene.find("asset"))
    root.find("worldbody").extend(scene.find("worldbody"))
    decorate(root, task)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def playback(case, seed, check=True):
    torch.set_num_threads(1)
    chosen = json.loads((OUT / "tuning.json").read_text())["selected"]
    records = []
    for m in ["B3", "V2-R"]:
        frames = []
        row = trial(m, case, seed, chosen["weight"], chosen["tail"], capture=frames)
        if check:
            saved = json.loads((RUN / f"final/{case}_{seed}_{m}.json").read_text())
            for k in ["poses", "events", "state", "u", "risk"]:
                np.testing.assert_allclose(row[k], saved[k], atol=1.0e-6)
        records.append((row, frames, metric(row)))
    return records


def movie_frames(case, seed, records):
    task = course(seed, case)
    m = visual_model(task)
    data = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance = 119, -25, 2.45
    opt = mj.MjvOption()
    opt.geomgroup[0] = 0
    opt.geomgroup[3:5] = 1
    title = font(26, True)
    label = font(17, True)
    text = font(16)
    number = font(21, True)
    small = font(14)
    names = {"barrier": "Barrier", "traction": "Low traction", "mixed": "Rough ground + barrier"}
    with mj.Renderer(m, height=326, width=616) as renderer:
        for i in range(1, END * 5, 2):
            im = Image.new("RGB", (W, H), BG)
            draw = ImageDraw.Draw(im)
            t, j = (i + 1) / 50, i // 5
            draw.text((20, 14), "LiteWorld", font=title, fill=FG)
            draw.text(
                (174, 20),
                "V2    /    " + names[case] + "    /    paired seed " + str(seed),
                font=text,
                fill=MUTED,
            )
            draw.text(
                (1256, 28),
                f"Target {task.speed:.2f} m/s       {t:04.2f} / 6.00 s",
                font=label,
                fill=FG,
                anchor="rm",
            )
            for k, (row, frames, stats) in enumerate(records):
                left = 18 + 628 * k
                draw.text(
                    (left, 62),
                    ["B3   ·   Historical MPC", "V2-R   ·   Visual risk MPC"][k],
                    font=label,
                    fill=[MUTED, CYAN][k],
                )
                end = j >= len(frames)
                idx = min(j, len(frames) - 1)
                q, image, risk, plan, pose, u, state = frames[idx]
                data.qpos[:] = q[-1 if end else i % 5]
                mj.mj_forward(m, data)
                cam.lookat[:] = data.qpos[:3] + np.array([0.32, 0, -0.045])
                renderer.update_scene(data, camera=cam, scene_option=opt)
                im.paste(Image.fromarray(renderer.render()), (left, 92))
                hit = np.any(np.array(row["events"])[: idx + 1, 2])
                status = (
                    "FALL" if end or row["events"][idx][1] else ("CONTACT" if hit else "RUNNING")
                )
                if i == END * 5 - 1 and status == "RUNNING":
                    status = "SUCCESS" if stats["success"] else "TIMEOUT"
                draw.text(
                    (left + 614, 70),
                    status,
                    anchor="rm",
                    font=label,
                    fill=GOLD if status in ("FALL", "CONTACT", "TIMEOUT") else FG,
                )
                x = row["poses"][idx + 1][0]
                draw.text(
                    (left, 427),
                    f"Forward position   {x:.2f} m     /     goal 4.10 m",
                    font=text,
                    fill=FG,
                )
                draw.text(
                    (left + 614, 437),
                    "Ended" if end else f"vx   {state[0]:+.2f} m/s",
                    font=label,
                    anchor="rm",
                    fill=MUTED,
                )
            draw.line((18, 465, 1260, 465), fill="#304053")
            draw.text((18, 478), "V2-R   /   Depth", font=label, fill=FG)
            dep = (
                Image.fromarray(255 - image)
                .resize((174, 174), Image.Resampling.NEAREST)
                .convert("RGB")
            )
            im.paste(dep, (18, 506))
            draw.text((18, 686), "White is near   ·   0–4 m", font=small, fill=MUTED)
            draw.text((251, 478), "Risk over the next 0.8 s", font=label, fill=FG)
            for a, (value, name) in enumerate(zip(risk, ["Instability", "Fall", "Collision"])):
                y = 521 + a * 53
                draw.text((251, y), name, font=text, fill=MUTED)
                draw.text((616, y), f"{100 * value:.1f}%", font=label, fill=FG, anchor="rt")
                draw.rectangle((251, y + 26, 616, y + 33), fill="#233C52")
                draw.rectangle(
                    (251, y + 26, 251 + 365 * value, y + 33), fill=GOLD if value > 0.35 else CYAN
                )
            draw.text((675, 478), "Planned path   /   0.8 s", font=label, fill=FG)
            draw.line((799, 513, 799, 683), fill="#668497", width=2)
            draw.line((686, 672, 912, 672), fill="#668497", width=2)
            for step in (0.5, 1.0):
                draw.line((694, 672 - step * 130, 908, 672 - step * 130), fill="#2D475E")
                draw.text(
                    (917, 672 - step * 130), f"{step:.1f} m", font=small, fill=MUTED, anchor="lm"
                )
            pts = [(799, 672)] + [(799 - 130 * dy, 672 - 130 * dx) for dx, dy in plan]
            draw.line(pts, fill=CYAN, width=4)
            for px, py in pts:
                draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=FG)
            draw.text((676, 686), "Robot frame   ·   forward is up", font=small, fill=MUTED)
            draw.text((1003, 478), "Command", font=label, fill=FG)
            for a, (name, v) in enumerate(zip(["vx", "vy", "yaw"], u)):
                draw.text((1003, 524 + a * 44), name, font=text, fill=MUTED)
                draw.text(
                    (1256, 524 + a * 44),
                    f"{v:+.2f} " + ("rad/s" if a == 2 else "m/s"),
                    anchor="rt",
                    font=number,
                    fill=FG,
                )
            if end:
                draw.rectangle((6, 471, 1274, 709), fill=BG)
                draw.text(
                    (640, 590),
                    "V2-R episode ended   /   final pose held",
                    anchor="mm",
                    font=number,
                    fill=GOLD,
                )
            draw.line((18, 721, 1260, 721), fill="#33485A", width=4)
            draw.line((18, 721, 18 + 1242 * t / 6, 721), fill=CYAN, width=4)
            for at, caption in [
                (task.change * 0.1, "Dynamics change"),
                (task.impact * 0.1, "Lateral push"),
            ]:
                px = 18 + 1242 * at / 6
                draw.line((px, 714, px, 728), fill=GOLD, width=3)
                draw.text(
                    (px, 734), caption, font=small, fill=GOLD if at < t else MUTED, anchor="mt"
                )
            yield im


def video():
    dest = OUT / "comparison.mp4"
    tmp = RUN / "render.mp4"
    p = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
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
    )
    try:
        for case in ["barrier", "traction", "mixed"]:
            records = playback(case, 600000)
            for frame in movie_frames(case, 600000, records):
                p.stdin.write(frame.tobytes())
    finally:
        p.stdin.close()
        code = p.wait()
    if code:
        raise RuntimeError("Video encoder failed")
    tmp.replace(dest)
    metadata = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_name,width,height,duration,nb_frames,r_frame_rate",
                "-of",
                "json",
                str(dest),
            ]
        )
    )
    assert int(metadata["streams"][0]["nb_frames"]) == 450
    write(OUT / "video.json", metadata)
