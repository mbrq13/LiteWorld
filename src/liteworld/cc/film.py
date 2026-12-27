"""Render actual matched trajectories. Run with MUJOCO_GL=egl."""

import subprocess
from functools import lru_cache

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .screen import ACTIONS, BASES, DATA, OUT, metric, simulator, table

BG = "#0d1928"
FG = "#edf4fa"
SUB = "#adbed0"
GOLD = "#ffbf71"
TEAL = "#69e0cc"
RED = "#ff8984"
LINE = "#33475a"
WIDTH = 610
NAMES = {
    "impulse": "Impulse",
    "force": "Sustained force",
    "actuator": "Motor gain loss",
    "friction": "Friction loss",
    "payload": "Added mass",
    "support": "Support drop",
}
UNITS = dict(
    impulse="N s", force="N", actuator="fraction", friction="fraction", payload="kg", support="m"
)


@lru_cache(None)
def font(size, bold):
    return ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)


def record(sim, kind, v, key, actions, expected):
    sim.reset(kind, v, key)
    frames = []
    for tick in range(185):
        sim.run(tick + 1, actions.get(tick, 0))
        q = sim.data.qpos.copy()
        R = np.empty(9)
        mj.mju_quat2Mat(R, q[3:7])
        vx, vy, _ = R.reshape(3, 3).T @ sim.data.qvel[:3]
        speed = sim.history()[-1, 6] / 2
        # Score and chart the original task, even during a command override.
        if not tick:
            ref = speed
        frames.append((q, sim.data.mocap_pos.copy(), sim.metrics(), np.hypot(vx - ref, vy)))
    if expected is not None:
        np.testing.assert_array_equal(metric(sim), expected)
    return frames, float(ref)


def label(draw, x, y, text, size=17, color=FG, bold=False, end=False):
    draw.text((x, y), text, font=font(size, bold), fill=color, anchor="rm" if end else "lm")


def panel(im, draw, renderer, sim, cam, frames, i, side, heading, actions):
    x = 22 + side * 626
    color = (GOLD, TEAL)[side]
    q, floor, m, err = frames[i]
    sim.data.qpos[:] = q
    sim.data.mocap_pos[:] = floor
    mj.mj_forward(sim.model, sim.data)
    cam.lookat[:] = q[:3] + [0.12, 0, -0.04]
    renderer.update_scene(sim.data, camera=cam)
    im.paste(Image.fromarray(renderer.render()), (x, 116))
    label(draw, x, 91, heading, 21, color, True)
    status = "Walking"
    if i >= m["onset"]:
        status = "Disturbed" if i < 85 else "Base control"
    for t, a in actions.items():
        if t <= i < t + 15 and a:
            status = ACTIONS[a].replace("_", " ").title()
    if i == 184:
        status = "Success" if m["success"] else "Tracking missed"
    if not m["survival"]:
        status = "Fall"
    label(
        draw,
        x + WIDTH,
        91,
        status,
        18,
        RED if status in ("Fall", "Tracking missed") else FG,
        True,
        True,
    )
    label(draw, x, 490, "Planar error", 16, SUB)
    label(draw, x + 128, 490, f"{err:.2f} m/s", 18, FG, True)
    label(draw, x + WIDTH, 490, f"Work    {m['energy']:.0f} J", 17, FG, False, True)

    def point(j, e):
        return (x + int((WIDTH - 1) * j / 184), 609 - int(min(e, 3) * 31))

    draw.rectangle([point(160, 3), point(184, 0)], fill="#1b3844")
    for v in (0, 1.5, 3):
        draw.line([point(0, v), point(184, v)], fill=LINE)
    for j in (m["onset"], 85, 105):
        draw.line([point(j, 3), point(j, 0)], fill=SUB if j != m["onset"] else RED)
    draw.line([point(j, frames[j][3]) for j in range(i + 1)], fill=color, width=3)
    draw.ellipse([a + d for d in (-4, 4) for a in point(i, err)], fill=color)
    label(draw, x, 631, "0–3 m/s   ·   vertical lines mark onset and both probes", 15, SUB)
    label(draw, x + WIDTH, 631, "Final 0.5 s", 15, TEAL, False, True)


def clip(kind, v, key, c, actions, expected, heading):
    sim = simulator(c)
    left, speed = record(sim, kind, v, key, {}, expected[0])
    right, _ = record(sim, kind, v, key, actions, expected[1])
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance = 116, -19, 1.73
    with mj.Renderer(sim.model, height=348, width=WIDTH) as renderer:
        for i in range(0, 185, 2):
            im = Image.new("RGB", (1280, 720), BG)
            draw = ImageDraw.Draw(im)
            label(draw, 22, 32, ("CTS100", "MoE-CTS137")[c] + "   /   " + NAMES[kind], 25, FG, True)
            label(
                draw,
                1258,
                32,
                f"{v:g} {UNITS[kind]}    ·    Target {speed:.2f} m/s    ·    Key {key}",
                18,
                SUB,
                False,
                True,
            )
            draw.line((22, 60, 1258, 60), fill=LINE)
            panel(im, draw, renderer, sim, cam, left, i, 0, "Frozen controller", {})
            panel(im, draw, renderer, sim, cam, right, i, 1, heading, actions)
            draw.line((22, 660, 1258, 660), fill=LINE)
            label(draw, 22, 688, "LITEWORLD     /     MuJoCo replay", 17, SUB, True)
            label(
                draw,
                640,
                688,
                "    ".join(f"{t / 50:.2f} s   {ACTIONS[a]}" for t, a in actions.items()),
                17,
                FG,
            )
            label(draw, 1258, 688, f"{(i + 1) / 50:.2f} s", 18, FG, True, True)
            yield im
        for _ in range(25):
            yield im


def movie(path, scenes):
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
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ff:
        for scene in scenes:
            for frame in clip(*scene):
                ff.stdin.write(frame.tobytes())
        ff.stdin.close()
        if ff.wait():
            raise RuntimeError("Failed to encode replay")
    tmp.replace(path)


def load_data(name):
    import json

    root = DATA / name
    n = json.loads((root / "manifest.json").read_text())["n"]
    blocks = []
    for p in sorted(root.glob("*.npz")):
        with np.load(p) as d:
            blocks.append(dict(d))
    # Acquisition histories carry controller order but no scenario key or outcomes.
    required = {"c", "x", "early", "steps"}
    if name != "rollin":
        required.add("key")
    if not blocks or not required.issubset(blocks[0]):
        raise ValueError("Missing replay fields")
    if any(b.keys() != blocks[0].keys() for b in blocks):
        raise ValueError("Inconsistent replay fields")
    d = {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    if any(len(column) != n for column in d.values()):
        raise ValueError("Incomplete replay")
    return d


def diagnostic():
    d = load_data("validation")
    records = []
    for c, name in enumerate(BASES):
        scenes = []
        for k in ("impulse", "force", "actuator", "payload"):
            idx = np.flatnonzero((d["kind"] == k) & (d["c"] == c) & ~d["early"])
            m = d["full"][idx]
            best = m[:, :, 4].argmax(1)
            gain = m[np.arange(len(idx)), best, 0] - m[:, 0, 0]
            # A curated save where available, otherwise first eligible key.
            j = int(gain.argmax())
            i = idx[j]
            a = int(best[j])
            seed = int(d["key"][i])
            scenes.append(
                (
                    k,
                    d["level"][i],
                    seed,
                    c,
                    {85: a},
                    m[j, [0, a]],
                    "Hindsight oracle   /   one decision",
                )
            )
            records.append(
                dict(
                    controller=name,
                    kind=k,
                    key=seed,
                    action=ACTIONS[a],
                    frozen=m[j, 0, 0],
                    oracle=m[j, a, 0],
                    eligible=len(idx),
                    saves=int(gain.sum()),
                )
            )
        movie(OUT / f"{name}_diagnostic.mp4", scenes)
    table(OUT / "diagnostic_clips.csv", records)


def learned():
    from .study import read

    a, b = load_data("id1"), load_data("id2")
    bank = read(OUT / "deployment.json")["bank"]
    choices = read(OUT / "id_choices.json")
    u, v, j = np.asarray(choices["static-conservative_11"]).T
    reference = a["full"][:, 0]
    result = b["full"][j, v]
    diff = result[:, 0] - reference[:, 0]
    scenes = []
    rows = []
    for c, name in enumerate(BASES):
        for group, mask in [
            ("save", diff > 0),
            ("harm", diff < 0),
            ("miss", (reference[:, 0] == 0) & (diff == 0)),
            ("abstain", (u + v == 0) & (reference[:, 0] == 1)),
        ]:
            candidates = np.flatnonzero(mask & (a["c"] == c))
            if not len(candidates):
                continue
            i = candidates[0]
            k, seed = a["kind"][i], a["key"][i]
            actions = {85: bank[u[i]], 105: bank[v[i]]}
            rows.append(
                dict(
                    controller=name,
                    key=seed,
                    kind=k,
                    group=group,
                    available=len(candidates),
                    first=ACTIONS[actions[85]],
                    second=ACTIONS[actions[105]],
                    frozen=reference[i, 0],
                    learned=result[i, 0],
                )
            )
            scenes.append(
                (
                    k,
                    a["level"][i],
                    seed,
                    c,
                    actions,
                    [reference[i], result[i]],
                    "Conservative GRU   /   seed 11",
                )
            )
    movie(OUT / "learned.mp4", scenes)
    table(OUT / "learned_clips.csv", rows)


if __name__ == "__main__":
    import sys

    if "learned" in sys.argv:
        learned()
    else:
        diagnostic()
