"""Classify missed recoveries and harms on completed early-force validation."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from liteworld.campaign.watchdog import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    panel = {}
    for path in sorted((args.run / "116").glob("*.*.*.json")):
        for row in read(path):
            key = row["controller"], row["key"]
            if key in panel:
                raise ValueError("Duplicate validation row")
            panel[key] = row
    counters = defaultdict(Counter)
    identities = set()
    with (args.run / "decisions.csv").open(newline="") as stream:
        for decision in csv.DictReader(stream):
            identity = decision["arm"], decision["controller"], decision["seed"], decision["key"]
            if identity in identities:
                raise ValueError("Duplicate fit decision")
            identities.add(identity)
            row = panel[decision["controller"], int(decision["key"])]
            if row["family"] != "force":
                continue
            actions = row["branches"]
            outcome = int(decision["success"])
            a = int(decision["action"])
            baseline = actions[0]["success"]
            if actions[a]["success"] != outcome:
                raise ValueError("Decision score differs from branch")
            can_rescue = not baseline and any(b["success"] for b in actions)
            label = decision["arm"], decision["controller"]
            counts = counters[label]
            counts["eligible_opportunity"] += can_rescue
            counts["saved"] += can_rescue and outcome
            counts["abstained_on_rescue"] += can_rescue and a == 0
            counts["wrong_action_on_rescue"] += can_rescue and a != 0 and not outcome
            counts["harmed"] += baseline and not outcome
            counts["Decisions"] += 1
    print(
        json.dumps(
            {"/".join(label): dict(counts) for label, counts in sorted(counters.items())},
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
