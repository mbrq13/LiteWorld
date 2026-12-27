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
INK, RUST = "#161616", "#922F0E"
FPS, INTRO_SECONDS, CASE_SECONDS, OUTRO_SECONDS = 25, 4, 11, 7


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


def film_camera(model, cam):
    """Fixed tracking geometry and downward illumination for the split screen."""
    cam.azimuth, cam.elevation, cam.distance = 114, -12, 1.34
    model.mat_texrepeat[model.material("groundplane").id, :] = 2
    start = model.tex_adr[model.texture("groundplane").id]
    model.tex_data[:start] = 236
    grid = model.tex_data[start:].reshape(-1, 3)
    grid[:] = np.where(grid[:, :1] > 215, [146, 150, 154], [124, 129, 132])
    model.vis.rgba.haze[:] = [0.925, 0.925, 0.925, 1]
    model.light_dir[0] = [0, 0, -1]
    model.light_diffuse[:] = 0.57
    model.light_specular[:] = 0.08
    model.vis.headlight.ambient[:] = 0.41
    model.vis.headlight.diffuse[:] = 0.29
    model.vis.quality.shadowsize = 2048
    model.vis.map.shadowclip = 1.6
    model.vis.map.shadowscale = 1


def tracking_view(renderer, cam, sim):
    x, y = sim.data.qpos[:2]
    cam.lookat[:] = [x - 0.05, y, 0.254]
    renderer.update_scene(sim.data, camera=cam)
    # Keep the directional light's shadow map centered as the base advances.
    renderer.scene.lights[1].pos[:] = [x, y, 1.5]
    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 1
    return Image.fromarray(renderer.render())


@lru_cache(None)
def font(size, bold, serif):
    from matplotlib import get_data_path

    if serif:
        name = "STIXGeneralBol.ttf" if bold else "STIXGeneral.ttf"
    else:
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / name), size)


def title(draw, x, y, label, size, *, bold=False, serif=False, color="white", width=1810):
    face = font(size, bold, serif)
    if draw.textlength(label, font=face) > width:
        raise ValueError(f"Caption exceeds the available width: {label}")
    draw.text((x, y), label, font=face, fill=color, anchor="mm")


def opening():
    image = Image.new("RGB", (1920, 1080), "black")
    draw = ImageDraw.Draw(image)
    title(draw, 960, 290, "LiteWorld", 124, bold=True, serif=True)
    title(draw, 960, 450, "Conservative Counterfactual Policy Improvement", 74, serif=True)
    title(draw, 960, 536, "for Quadrupedal Locomotion", 74, serif=True)
    title(draw, 960, 710, "Mitshell Ramos", 54, serif=True)
    title(draw, 960, 926, "Unitree Go2 in MuJoCo    ·    Half-speed playback", 39)
    return image


def closing():
    """Use all main-test keys and fits for context, independent of clip selection."""
    with (OUT / "summary.csv").open() as f:
        scores = {
            (r["controller"], r["method"]): float(r["success"])
            for r in csv.DictReader(f)
            if r["split"] == "id"
        }
    image = Image.new("RGB", (1920, 1080), "black")
    draw = ImageDraw.Draw(image)
    title(draw, 960, 196, "Recovery across six disturbances", 87, serif=True, bold=True)
    title(draw, 960, 310, "Main simulation test, averaged over three training seeds", 45)
    for x, label in zip((560, 1010, 1430), ("Controller", "Original", "With LiteWorld")):
        title(draw, x, 500, label, 54, serif=True, bold=True)
    draw.line((334, 556, 1630, 556), fill="white", width=2)
    for y, controller, name in [(632, "cts", "CTS100"), (743, "moe", "MoE-CTS137")]:
        title(draw, 560, y, name, 49)
        for x, method in [(1010, "frozen"), (1430, "static-conservative")]:
            title(draw, x, y, f"{scores[controller, method]:.2%}", 49)
    title(draw, 960, 923, "Recovery improved on CTS100. No clear gain was found on MoE-CTS137.", 44)
    return image


def captions(key, t, target, sims):
    """Narrate the four verified examples. Times refer to the physical clock."""
    nominal = key == 9060000
    if t < PROBES[0]:
        setup = f"Both robots start with a forward command of {target:.2f} m/s."
        onset = sims[0].metrics()["onset"] / 50
        if nominal:
            return "Nominal walking", setup
        return f"At {onset:.2f} s, all twelve motor gains drop by half.", setup
    if t < END:
        return {
            7040003: (
                "LiteWorld commands a crouch for 0.30 s.",
                "The joint offsets end at 2.00 s. Motor gain stays low.",
            ),
            7040000: (
                "LiteWorld adds a 0.65 m/s command to the left.",
                "After 0.30 s, the original forward command returns.",
            ),
            9060000: (
                "LiteWorld makes no correction.",
                "The two robots follow identical trajectories.",
            ),
            7040012: (
                "LiteWorld selects an extension, then a crouch.",
                "The second correction starts at 2.10 s.",
            ),
        }[key]
    if key == 7040003:
        return (
            "The baseline drops below the 0.16 m height limit.",
            "The robot on the right stays above it and tracks the command.",
        )
    if key == 7040000:
        return (
            "Only the robot on the right meets the tracking limit.",
            "The limit is 0.35 m/s mean planar velocity error over the final 0.50 s.",
        )
    if nominal:
        return (
            "Both robots track the command.",
            "LiteWorld abstains at both decision times, 1.70 s and 2.10 s.",
        )
    return (
        "The robot on the right falls during the crouch.",
        "CTS100 alone tracks the command.",
    )


def frame(key, t, actions, target, sims, pair):
    image = Image.new("RGB", (1920, 1080), "black")
    draw = ImageDraw.Draw(image)
    for i, name in enumerate(("CTS100", "CTS100 + LiteWorld")):
        image.paste(pair[i], (960 * i, 0))
        x = 480 + 960 * i
        title(draw, x, 82, name, 57, bold=True, color=INK, width=735)
        m = sims[i].metrics()
        if t == END:
            if key == 7040003:
                height = sims[i].data.qpos[2] - sims[i].data.mocap_pos[0, 2]
                result = f"Base height   {height:.3f} m"
            elif key == 7040012:
                result = "Success" if m["success"] else "Fall"
            else:
                result = f"Mean error   {m['error']:.3f} m/s"
            title(draw, x, 164, result, 45, color=INK)
        elif m["fall"] >= 0:
            title(draw, x, 164, "Fall", 45, bold=True, color=RUST)
        elif i:
            for tick, action in actions.items():
                if action and tick <= t < tick + 15:
                    label = {"crouch": "Crouch", "extend": "Extend", "left": "Move left"}
                    title(draw, x, 164, label[ACTIONS[action]], 45, bold=True, color=RUST)
    draw.line((960, 218, 960, 911), width=3, fill="white")
    title(draw, 960, 74, f"{t / 50:.2f} s", 41, color=INK)
    title(draw, 960, 133, "0.5× speed", 33, color=INK)
    headline, detail = captions(key, t, target, sims)
    title(draw, 960, 963, headline, 48, bold=True)
    title(draw, 960, 1031, detail, 41)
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
        str(FPS),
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
    film_camera(sims[0].model, cam)
    with mj.Renderer(sims[0].model, width=960, height=912) as renderer:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe:
            try:
                intro = opening().tobytes()
                for _ in range(INTRO_SECONDS * FPS):
                    pipe.stdin.write(intro)
                for key in CASES:
                    for t, actions, target in trial(key, sims, selector):
                        pair = [tracking_view(renderer, cam, sim) for sim in sims]
                        data = frame(key, t, actions, target, sims, pair).tobytes()
                        for _ in range(CASE_SECONDS * FPS - END if t == END else 1):
                            pipe.stdin.write(data)
                outro = closing().tobytes()
                for _ in range(OUTRO_SECONDS * FPS):
                    pipe.stdin.write(outro)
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
                "-ss",
                str(INTRO_SECONDS),
                "-t",
                str(CASE_SECONDS),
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
