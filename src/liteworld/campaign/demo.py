"""Run a synchronized development replay in MuJoCo."""

import argparse
import json
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from PIL import Image, ImageDraw

from liteworld.campaign.physics import FIXED, SHAPED, ClippedSim
from liteworld.cc.demo import camera, font, views

PROBE = 85
END = 185
WIDTH = 512
HEIGHT = 336


def comparison(controller, key, action):
    sims = [ClippedSim(controller), ClippedSim(controller)]
    for sim in sims:
        sim.reset("actuator", 0.60, key)
    for tick in range(END + 1):
        if tick <= PROBE:
            np.testing.assert_array_equal(sims[0].history(), sims[1].history())
            np.testing.assert_array_equal(sims[0].data.qpos, sims[1].data.qpos)
        yield tick, sims
        if tick < END:
            sims[0].run(tick + 1)
            sims[1].pulse(tick + 1, action if tick == PROBE else "noop")


def captioned(renderer, cam, sims, tick, controller, action):
    frames = views(renderer, cam, sims)
    image = Image.new("RGB", (2 * WIDTH, HEIGHT + 70), "#f8f8f8")
    draw = ImageDraw.Draw(image)
    labels = ("Frozen policy", f"Fixed correction: {action.replace('_', ' ')}")
    for index, (frame, label) in enumerate(zip(frames, labels)):
        image.paste(frame, (WIDTH * index, 36))
        draw.text((WIDTH * index + 14, 8), label, font=font(18, True, False), fill="#151515")
    name = "CTS100" if controller == "cts" else "MoE-CTS137"
    stamp = f"{name}  |  60% motor gain loss  |  {tick / 50:.2f} s"
    if tick == END:
        outcomes = ["recovered" if s.metrics()["success"] else "missed recovery" for s in sims]
        stamp += f"  |  {outcomes[0]} / {outcomes[1]}"
    draw.text((14, HEIGHT + 44), stamp, font=font(17, False, False), fill="#262626")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", choices=("cts", "moe"), default="moe")
    parser.add_argument("--key", type=int, default=11_000_000)
    parser.add_argument("--action", choices=FIXED + SHAPED, default="extend")
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--still", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ExitStack() as stack:
        renderer = None
        player = None
        encoder = None
        for tick, sims in comparison(args.controller, args.key, args.action):
            if tick == 0 and args.viewer:
                from mujoco.viewer import launch_passive

                player = stack.enter_context(launch_passive(sims[1].model, sims[1].data))
            if tick == 0 and (args.video or args.still):
                cam = camera(sims[0].model)
                renderer = stack.enter_context(mj.Renderer(sims[0].model, HEIGHT, WIDTH))
                if args.video:
                    encoder = stack.enter_context(
                        subprocess.Popen(
                            [
                                "ffmpeg",
                                "-v",
                                "error",
                                "-n",
                                "-f",
                                "rawvideo",
                                "-pixel_format",
                                "rgb24",
                                "-video_size",
                                f"{2 * WIDTH}x{HEIGHT + 70}",
                                "-framerate",
                                "25",
                                "-i",
                                "-",
                                "-an",
                                "-c:v",
                                "libx264",
                                "-crf",
                                "20",
                                "-pix_fmt",
                                "yuv420p",
                                "-movflags",
                                "+faststart",
                                str(args.video),
                            ],
                            stdin=subprocess.PIPE,
                        )
                    )
            if args.viewer and player.is_running():
                player.sync()
                time.sleep(0.02)
            if renderer and (tick % 2 == 0 or tick == END):
                picture = captioned(renderer, cam, sims, tick, args.controller, args.action)
                if args.still and tick == END:
                    picture.save(args.still)
                if encoder:
                    encoder.stdin.write(picture.tobytes() * (25 if tick == END else 1))
        if encoder:
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg failed")
    print(
        json.dumps(
            {
                "controller": args.controller,
                "key": args.key,
                "action": args.action,
                "frozen": sims[0].metrics(),
                "fixed": sims[1].metrics(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
