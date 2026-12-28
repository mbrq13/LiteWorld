# Development status · 2026-12-27

The local service started at 22:24 Lima time. It advanced the first 512-world uniform run past 425,984 training transitions. Its first 90-second sample recorded 74 °C and 645 MiB device memory in use. This is a launch record. Use `.venv/bin/liteworld gpu-rl status` for current progress.

- [Research decisions](RESEARCH.md) and [architecture](ARCHITECTURE.md)
- [Benchmark and parity](BENCHMARKS.md)
- [Pilot results](EXPERIMENTS.md) and [native replay](../../media/go2-pilot.mp4)
- [Training rules](TRAINING.md) and [commands](REPRODUCE.md)

Six tests cover likelihoods, clipping, bootstrap, both frozen exports, partial resets, gradients and synthetic child outcomes. GPU integration, resume, native evaluation and rendering were exercised separately.

The long comparison is pending. No worker was dispatched. There is no account switching, model invocation or remote incident delivery. Check local watch.jsonl and queue.json. The queue does not identify every type of learning divergence or guarantee survival of logout.

Open work includes recorded multiworld training footage, wider domain randomization, adaptive architectures, multiple seeds, systematic physics cost ablations, horizon and precision tuning, and comparison with additional historical controllers. No historical reserved splits were read.
