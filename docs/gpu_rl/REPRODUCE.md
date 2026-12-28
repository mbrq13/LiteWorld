# Local commands

Run from the LiteWorld root. Keep the two isolated environments described in [the backend probe](../research/BACKENDS.md). The installed Warp environment here is named .venv-crs-warp and exposes the existing Torch libraries read-only. Use the native environment for evaluation. The shared lock path is configured in gpu_rl/cli.py. Run only one GPU job at a time.

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
sha256sum --quiet -c results/cf/gauge_assets.sha256
.venv/bin/python -m pytest -q tests/test_gpu_rl.py
.venv/bin/liteworld gpu-rl status
.venv-crs-warp/bin/python -m liteworld.cli gpu-rl benchmark
.venv/bin/python -m liteworld.gpu_rl.parity native
.venv-crs-warp/bin/python -m liteworld.gpu_rl.parity warp
.venv-crs-warp/bin/python -m liteworld.cli gpu-rl train --run example --mode sgs --steps 32768
.venv-crs-warp/bin/python -m liteworld.cli gpu-rl resume --run example --steps 163840
.venv/bin/liteworld gpu-rl evaluate --run example
.venv/bin/liteworld gpu-rl visualize --run example
```

For the persistent local queue, use the following once. The transient user service is independent of the chat. Sleep pauses compute and logout or reboot can stop the service. The deadline is stored on disk. Reuse the same prefix for recovery. Choose a fresh prefix for a new experiment.

```bash
export XDG_RUNTIME_DIR=/run/user/$(id -u)
systemd-run --user --unit=liteworld-go2-v1 --collect --working-directory="$PWD" \
  --setenv=PYTHONPATH="$PWD/src" --setenv=MUJOCO_GL=egl --setenv=OMP_NUM_THREADS=1 \
  --setenv=OPENBLAS_NUM_THREADS=1 --property=Nice=5 --property=Restart=on-failure \
  --property=RestartSec=45 --property=RuntimeMaxSec=24h \
  "$PWD/.venv-crs-warp/bin/python" -u -m liteworld.cli gpu-rl watchdog
systemctl --user status liteworld-go2-v1
```

To stop only this campaign use `systemctl --user stop liteworld-go2-v1`. The most recent periodic checkpoint can precede the last heartbeat by up to ten updates. Runtime artifacts are under runs/gpu_rl, excluded from Git.
