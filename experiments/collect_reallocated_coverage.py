"""Collect new nominal traces for the 800 ms ramp and its matched controls."""

import argparse
from pathlib import Path

from collect_gradual_feasibility import GRADUAL
from collect_tactile_feasibility import FRICTIONS, collect


SPLITS = {"calibration": range(9000, 9128), "test": range(9200, 9584)}
PROFILES = {name: GRADUAL[name] for name in ("control", "ramp20")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/reallocated-coverage-data-v1"))
    parser.add_argument("--workers", type=int, choices=range(1, len(FRICTIONS) + 1), default=len(FRICTIONS))
    args = parser.parse_args()
    output = args.output / args.split
    output.mkdir(parents=True, exist_ok=False)
    collect(output, args.source, tuple(SPLITS[args.split]), args.workers, profiles=PROFILES)
