"""Render two synchronized fixed durations on a diagnostic Go2 key."""

import argparse
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from PIL import Image, ImageDraw

from liteworld.cc.demo import camera, font, views
from liteworld.reset_learning.sim import END, ResetSim, scenario


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--still", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    spec = scenario(211000035, "stress")
    sims = [ResetSim("cts"), ResetSim("cts")]
    for sim in sims:
        sim.configure(spec)
    width, height = 512, 320
    cam = camera(sims[0].model)
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width * 2}x{height + 64}",
        "-r",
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
        str(args.video),
    ]
    with (
        mj.Renderer(sims[0].model, height, width) as renderer,
        subprocess.Popen(command, stdin=subprocess.PIPE) as video,
    ):
        for tick in range(END + 1):
            if tick <= spec.start:
                np.testing.assert_array_equal(sims[0].data.qpos, sims[1].data.qpos)
            if tick == spec.start:
                for sim, duration in zip(sims, (15, 45)):
                    sim.arm(duration)
            if tick % 2 == 0 or tick == END:
                frame = Image.new("RGB", (2 * width, height + 64), "#f7f7f7")
                for idx, picture in enumerate(views(renderer, cam, sims)):
                    frame.paste(picture, (width * idx, 32))
                draw = ImageDraw.Draw(frame)
                for idx, duration in enumerate((15, 45)):
                    draw.text(
                        (width * idx + 12, 8),
                        f"CTS100 · boost for {duration * 20} ms",
                        font=font(17, True, False),
                        fill="#191919",
                    )
                label = f"Calibration example 211000035  |  Simulated time {tick / 50:.2f} s"
                if tick == END:
                    label += "  |  Short: failure  ·  Long: recovery"
                    if [sim.outcome()["success"] for sim in sims] != [0, 1]:
                        raise ValueError("Illustration differs from recorded calibration outcome")
                    if args.still:
                        frame.save(args.still)
                draw.text((12, height + 40), label, font=font(15, False, False), fill="#191919")
                video.stdin.write(frame.tobytes() * (25 if tick == END else 1))
            if tick < END:
                for sim in sims:
                    sim.run(tick + 1)
        video.stdin.close()
        if video.wait():
            raise RuntimeError("FFmpeg failed")


if __name__ == "__main__":
    main()
