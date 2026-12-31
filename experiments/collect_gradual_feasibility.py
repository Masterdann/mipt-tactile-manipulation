"""Collect separate nominal calibration and test cohorts for matched-impulse ramps."""

import argparse
from pathlib import Path

from collect_tactile_feasibility import FRICTIONS, PROFILES, STEP_S, collect

SPLITS = {"calibration": tuple(range(7800, 7928)), "test": tuple(range(8000, 8384))}


def linear_ramp(frames):
    return tuple(16 * k / sum(range(1, frames + 1)) for k in range(1, frames + 1))


GRADUAL = {"control": PROFILES["control"], "ramp": PROFILES["ramp"],
           "ramp12": linear_ramp(12), "ramp20": linear_ramp(20)}


def main(*, splits=SPLITS, default_output=Path("runs/gradual-feasibility-data-v1")):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=splits)
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--workers", type=int, choices=range(1, len(FRICTIONS) + 1), default=len(FRICTIONS))
    args = parser.parse_args()
    assert all(abs(sum(profile) * STEP_S - .64) < 1e-12
               for name, profile in GRADUAL.items() if name != "control")
    output = args.output / args.split
    output.mkdir(parents=True, exist_ok=False)
    collect(output, args.source, splits[args.split], args.workers, profiles=GRADUAL)


if __name__ == "__main__":
    main()
