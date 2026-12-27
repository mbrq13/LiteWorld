# Matched Go2 demonstration

[Watch the full comparison](https://raw.githubusercontent.com/mbrq13/LiteWorld/main/media/comparison.mp4) · [Preview](../../media/preview.gif) · [Source](../../src/liteworld/cc/demo.py) · [Physics and scoring](PHYSICS.md)

The left and right panels run two copies of the frozen CTS100 export. The
right panel also runs the static LiteWorld selector trained with seed 11.
Both copies start from the same pose, joint state, command, memory and
perturbation draw. Each solves its own MuJoCo dynamics. In the film each camera
follows its own base horizontally with identical offset, height, angle,
distance and illumination. The floor moves relative to each robot.
Screen position alone does not measure distance traveled. The report
stills retain the shared camera centered between the two bases.

## Run from a checkout

Follow [installation](INSTALL.md) through the Go2 asset download. Use the
repository root and the active environment. The demo reads a few rows
directly from the checked-in replay archive, so unpacking is optional.

```bash
export PYTHONPATH="$PWD/src" LW_CC_ROOT="$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m liteworld.cc.demo --check
```

This executes all eight rollouts on CPU with no display, renderer or
video dependencies. Each trial checks the two poses, velocities and
observation histories at every tick through the first decision and
throughout nominal walking. At 3.70 s it checks both live actions and all
eight archived endpoint fields per branch for exact agreement. The
outcome rows are read only after the trial. A mismatch stops execution.
Floating-point kernels can vary across machines. Use the pinned Linux
environment and thread settings for comparison.

For interactive playback on a graphical desktop, install FFplay (part of
the Ubuntu `ffmpeg` package) and run the following command. Press **Space**
to pause or resume, **S** to advance one frame while paused, or **Q** to
exit. Each invocation simulates the four cases from reset. A slow renderer
can limit wall-clock playback.

```bash
python -m liteworld.cc.demo --interactive
```

For offline export with EGL and FFmpeg including libx264, run one of
these commands. Both regenerate the [report frames](../../paper/frames).
Both also write [base clearance](../../paper/frames/clearance.csv) for
key 7040003. Each row gives the control boundary tick (0–185) and the
CTS100 and augmented base heights in metres above the current floor.
Divide the tick by 50 for seconds from reset. Failure detection runs at
500 Hz and can occur between these samples. The second command also
replaces the 1920 × 1080 MP4 and animated GIF in
`media/`. Rendering requires an OpenGL implementation, even headlessly.
Pixel values and compressed file sizes may differ across drivers and
codec versions.

```bash
MUJOCO_GL=egl python -m liteworld.cc.demo --stills
MUJOCO_GL=egl python -m liteworld.cc.demo --export
```

## Interpreting the film

The 55 s film opens with the study title and author. In each comparison
the clock shows seconds since reset. The two views advance together,
one frame per 20 ms control tick at 25 frames/s. Playback therefore
takes 7.40 s for 3.70 s of motion. Each final frame holds for 3.60 s.
The preview samples the first comparison without the opening title.

The first caption gives the forward command and any disturbance.
All twelve motor gains remain halved after the stated onset. During a
correction, its name appears in rust under the right controller label.
The label disappears on expiry or failure. CTS100 continues to run
during command edits and joint offsets. The nominal trial has no gain loss.

| Film time | Key | Loss onset | Choice at 1.70 s | Choice at 2.10 s | Frozen → augmented |
|---|---:|---:|---|---|---|
| 0:04–0:15 | 7040003 | 1.58 s | crouch | abstain | fall → success |
| 0:15–0:26 | 7040000 | 1.52 s | left | abstain | tracking miss → success |
| 0:26–0:37 | 9060000 | — | abstain | abstain | success → success |
| 0:37–0:48 | 7040012 | 1.54 s | extend | crouch | success → fall |

The closing table (0:48–0:55) reads the main simulation test from
[summary.csv](../../results/cc/summary.csv). It covers all six disturbance
families and averages the augmented controller over three training seeds.
Only CTS100 and seed 11 appear in the four clips. The MoE-CTS137
comparison in the table shows no clear improvement.

Cases were chosen after evaluation to illustrate distinct outcomes. In
archive order these are the first actuator save from a fall, first
actuator save from a tracking miss, first sham and first actuator harm.
The preview and paper show the first segment only. For context, the
96 CTS actuator keys for this particular fit include 48 gains, 2 losses
and 46 unchanged binary outcomes. The four examples do not estimate
performance. See [all results by family](../../results/cc/families.csv)
for the pooled estimates.

In the first trial the last frame shows base height above the plane.
A fall includes clearance below 0.16 m, even if the robot never rolls
over. The next two trials report mean body-frame planar velocity error
relative to the original command over the last 0.50 s. The 0.35 m/s
threshold applies to that mean. Final success also requires survival
and the yaw-rate and upright criteria in the [scoring contract](PHYSICS.md).

In the last trial the second intervention ends early when the robot
fails during tick 113. The simulator sets motor commands to zero after
failure. Subsequent passive motion cannot restore success.
