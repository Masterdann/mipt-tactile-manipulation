"""Collect matched 800 ms ramps and zero-force controls with observable cube pose."""

import argparse
from pathlib import Path

from collect_reallocated_coverage import FRICTIONS, PROFILES, collect


SPLITS = {"train": range(9600, 9984), "calibration": range(10000, 10128), "test": range(10200, 10584)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=SPLITS)
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/directional-coverage-data-v1"))
    parser.add_argument("--workers", type=int, choices=range(1, len(FRICTIONS) + 1), default=len(FRICTIONS))
    args = parser.parse_args()
    output = args.output / args.split
    output.mkdir(parents=True, exist_ok=False)
    collect(output, args.source, tuple(SPLITS[args.split]), args.workers, profiles=PROFILES, include_pose=True)
