"""Export project experiment events without IDE receipts or local paths."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    for phase in sorted(args.runs.glob("phase-*")):
        registry = phase / "registry.jsonl"
        if not registry.exists():
            continue
        for line in registry.read_text().splitlines():
            row = json.loads(line)
            event = row["event"]
            record = {
                "phase": phase.name.removeprefix("phase-"),
                "time": row["time"],
                "event": event,
            }
            for field in ("job", "attempt", "key", "state", "outcome", "classification", "failure"):
                if field in row:
                    record[field] = row[field]
            if event in ("telemetry", "transition"):
                for field in ("gpu", "host_cpu_percent", "count", "total", "metrics", "result"):
                    if field in row:
                        record[field] = row[field]
                if "jobs" in row:
                    record["jobs"] = {
                        job: {
                            k: v
                            for k, v in detail.items()
                            if k
                            in (
                                "status",
                                "attempt",
                                "count",
                                "total",
                                "metrics",
                                "per_second",
                                "cpu_percent",
                                "checkpoint",
                                "heartbeat",
                            )
                        }
                        for job, detail in row["jobs"].items()
                    }
            print(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    main()
