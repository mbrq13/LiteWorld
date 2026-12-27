"""Matched live CTS100 rollouts. See docs/cc/DEMO.md for cases and playback."""

import argparse
import csv
import hashlib
import json
import subprocess
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .deploy import Selector
from .screen import OUT, metric
from .sim import ACTIONS, Sim

# First CTS row of each illustrated outcome stratum, fixed static fit 11.
# Keys and row indices are for verification. No stored action drives the simulator.
CASES = {7040003: 774, 7040000: 768, 9060000: 0, 7040012: 792}
STILLS = (85, 95, 130, 185)
PROBES = (85, 105)
END = 185
MEDIA = Path("media")
FRAMES = Path("paper/frames")
INK, BASE, BLUE, ORANGE = "#182635", "#485766", "#0072B2", "#B64A00"


def verify(key, actions, sims):
    """Compare the two live endpoints and selections against the archived branches."""
    split = "sham" if key == 9060000 else "id"
    i = CASES[key]
    u, v, j = json.loads((OUT / f"{split}_choices.json").read_text())["static-conservative_11"][i]
    with ZipFile(OUT / "replay.zip") as archive:
        for stage, index, column, sim in zip("12", [i, j], [0, v], sims):
            root = f"datasets/cc/{split}{stage}"
            manifest = json.loads(archive.read(f"{root}/manifest.json"))
            off = index % manifest["chunk"]
            with np.load(BytesIO(archive.read(f"{root}/{index - off:06}.npz"))) as block:
                np.testing.assert_equal(int(block["key"][off]), key)
                np.testing.assert_equal(int(block["c"][off]), 0)
                np.testing.assert_array_equal(metric(sim), block["full"][off, column])
            bank = manifest["bank"]
            np.testing.assert_equal(actions, {85: bank[u], 105: bank[v]})
    print(key, [ACTIONS[a] for a in actions.values()], "verified", *map(metric, sims), flush=True)


def trial(key, sims, selector):
    """Yield synchronous states at the control clock, including both boundaries."""
    sham = key == 9060000
    for sim in sims:
        sim.reset("sham" if sham else "actuator", 0 if sham else 0.5, key)
    target = float(sims[0].history()[-1, 6]) / 2
    actions = {}
    for t in range(END + 1):
        if t <= PROBES[0] or sham:
            np.testing.assert_array_equal(sims[0].data.qpos, sims[1].data.qpos)
            np.testing.assert_array_equal(sims[0].data.qvel, sims[1].data.qvel)
            np.testing.assert_array_equal(sims[0].history(), sims[1].history())
        if t in PROBES and sims[1].metrics()["survival"]:
            actions[t] = selector(sims[1].history(), "cts")
        if t == END:
            verify(key, actions, sims)
        yield t, actions, target
        if t < END:
            sims[0].run(t + 1)
            sims[1].run(t + 1, actions.get(t, 0))


def camera(model):
    """Only visual properties change. Both views share the same renderer and pose."""
    model.mat_reflectance[:] = 0
    model.mat_texrepeat[model.material("groundplane").id, :] = 3
    start = model.tex_adr[model.texture("groundplane").id]
    model.tex_data[:start] = 245
    grid = model.tex_data[start:].reshape(-1, 3)
    grid[:] = np.where(
        grid[:, :1] > 150,
        [150, 162, 173],
        np.where(grid[:, :1] > 40, [220, 226, 232], [209, 216, 222]),
    )
    model.vis.rgba.haze[:] = [0.95, 0.97, 0.98, 1]
    model.light_diffuse[:] = 0.42
    model.vis.headlight.ambient[:] = 0.32
    model.vis.headlight.diffuse[:] = 0.52
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance = 119, -17, 1.32
    return cam


def views(renderer, cam, sims):
    midpoint = np.mean([s.data.qpos[:2] for s in sims], axis=0)
    cam.lookat[:] = [*midpoint, 0.235]
    pair = []
    for sim in sims:
        renderer.update_scene(sim.data, camera=cam)
        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        pair.append(Image.fromarray(renderer.render()))
    return pair


@lru_cache(None)
def font(size, bold):
    from matplotlib import get_data_path

    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / name), size)


def frame(key, t, actions, target, sims, pair):
    image = Image.new("RGB", (1920, 1080), "white")
    draw = ImageDraw.Draw(image)

    def text(x, y, label, size=31, color=INK, bold=False, end=False):
        draw.text((x, y), label, font=font(size, bold), fill=color, anchor="rm" if end else "lm")

    nominal = key == 9060000
    onset = sims[0].metrics()["onset"]
    title = "Nominal walking" if nominal else "50% motor gain loss"
    text(40, 60, title, 49, bold=True)
    text(1880, 60, f"Go2    /    Target  {target:.2f} m/s    /    Key  {key}", 32, BASE, end=True)
    for i, (name, color) in enumerate([("CTS100", BASE), ("CTS100 + LiteWorld", BLUE)]):
        x = 40 + 940 * i
        status, paint = "Walking", BASE
        m = sims[i].metrics()
        if not nominal and t >= onset:
            status = "Reduced gain"
        if i:
            for tick, action in actions.items():
                if action and tick <= t < tick + 15:
                    status, paint = ACTIONS[action].capitalize(), ORANGE
        if t == END:
            status = "Success" if m["success"] else "Tracking miss"
        if m["fall"] >= 0:
            status, paint = "Fall", INK
        draw.line((x, 119, x + 900, 119), width=5, fill=color)
        text(x, 168, name, 38, color, True)
        text(x + 900, 168, status, 32, paint, True, True)
        image.paste(pair[i], (x, 211))
        text(x, 850, f"Base height   {sims[i].data.qpos[2]:.2f} m", 31)
        if t >= 25:
            text(x + 900, 850, f"Planar error (0.5 s)   {m['error']:.2f} m/s", 31, end=True)

    def at(tick):
        return round(40 + 1840 * tick / END)

    draw.line((40, 922, 1880, 922), width=7, fill="#D5DDE4")
    draw.line((40, 922, at(t), 922), width=7, fill=BASE)
    if not nominal:
        draw.line((at(onset), 901, at(onset), 943), width=4, fill=INK)
    for tick in PROBES:
        if actions.get(tick):
            stop = min(t, tick + 15)
            if sims[1].metrics()["fall"] >= 0:
                stop = min(stop, sims[1].metrics()["fall"] + 1)
            draw.line((at(tick), 922, at(stop), 922), width=13, fill=ORANGE)
        draw.line((at(tick), 901, at(tick), 943), width=4, fill=BLUE)
    draw.ellipse((at(t) - 12, 910, at(t) + 12, 934), fill=INK)
    text(40, 1002, f"{t / 50:.2f} s", 37, bold=True)
    text(273, 1002, "0.5× speed", 30, BASE)
    if not nominal:
        text(570, 1002, f"{onset / 50:.2f} s   loss", 31)
    for x, tick in zip((961, 1440), PROBES):
        name = "probe"
        if tick in actions:
            name = ACTIONS[actions[tick]] if actions[tick] else "abstain"
        text(
            x, 1002, f"{tick / 50:.2f} s   {name}", 31, ORANGE if actions.get(tick) else BLUE, True
        )
    return image


def stills(sims, selector, cam):
    FRAMES.mkdir(parents=True, exist_ok=True)
    clearances = []
    with mj.Renderer(sims[0].model, width=1280, height=960) as renderer:
        for t, _, _ in trial(7040003, sims, selector):
            z = [float(s.data.qpos[2] - s.data.mocap_pos[0, 2]) for s in sims]
            clearances.append([t, *z])
            if t in STILLS:
                for arm, view in zip(("cts", "liteworld"), views(renderer, cam, sims)):
                    view.save(FRAMES / f"{arm}_{t}.png")
    with (FRAMES / "clearance.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["tick", "cts", "liteworld"])
        writer.writerows(clearances)


def movie(sims, selector, cam, interactive):
    raw = [
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1920x1080",
        "-framerate",
        "25",
        "-i",
        "-",
    ]
    if interactive:
        cmd = [
            "ffplay",
            "-autoexit",
            "-window_title",
            "LiteWorld | Space: pause   S: step   Q: exit",
            "-x",
            "1152",
            "-y",
            "648",
            *raw,
        ]
    else:
        MEDIA.mkdir(exist_ok=True)
        tmp = MEDIA / "comparison.tmp.mp4"
        cmd = [
            "ffmpeg",
            "-y",
            *raw,
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp),
        ]
    with mj.Renderer(sims[0].model, width=900, height=580) as renderer:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
            try:
                for key in CASES:
                    for t, actions, target in trial(key, sims, selector):
                        pair = views(renderer, cam, sims)
                        data = frame(key, t, actions, target, sims, pair).tobytes()
                        for _ in range(40 if t == END else 1):
                            pipe.stdin.write(data)
                pipe.stdin.close()
            except BrokenPipeError:
                if interactive and pipe.wait() == 0:
                    return
                raise
            if pipe.wait():
                raise RuntimeError(f"{cmd[0]} failed")
    if not interactive:
        path = MEDIA / "comparison.mp4"
        tmp.replace(path)
        filters = (
            "fps=25/2,scale=832:-2:flags=lanczos,split[x][y];"
            "[x]palettegen=stats_mode=full[p];[y][p]paletteuse=dither=none"
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-t",
                "9",
                "-i",
                str(path),
                "-filter_complex",
                filters,
                "-loop",
                "0",
                str(MEDIA / "preview.gif"),
            ],
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="simulate and verify without rendering")
    modes.add_argument("--stills", action="store_true", help="write the paper frames only")
    modes.add_argument("--export", action="store_true", help="write paper frames, MP4 and preview")
    modes.add_argument("--interactive", action="store_true", help="view simulation with FFplay")
    args = parser.parse_args()
    expected = (OUT / "replay.sha256").read_text().split()[0]
    if hashlib.sha256((OUT / "replay.zip").read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected replay archive digest")
    sims = Sim("cts"), Sim("cts")
    selector = Selector(11)
    if args.check:
        for key in CASES:
            for _ in trial(key, sims, selector):
                pass
    else:
        cam = camera(sims[0].model)
        if args.stills or args.export:
            stills(sims, selector, cam)
        if not args.stills:
            movie(sims, selector, cam, args.interactive)


if __name__ == "__main__":
    main()
