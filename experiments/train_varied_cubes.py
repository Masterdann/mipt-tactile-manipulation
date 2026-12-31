"""Retrain the touch alarm and the yaw estimator on cubes of many sizes and weights, keeping the tested ones out.

alarm-collect, alarm-train: as train_multidirection_alarm.py, with another cube for every seed and friction.
yaw-collect, yaw-train:     as train_yaw_estimator.py, with the new alarm and another cube for every seed, friction and round.
"""

import argparse
from pathlib import Path

import numpy as np

import train_multidirection_alarm as alarm
import train_yaw_estimator as yaw
from run_new_cubes import NOMINAL_SIDE_CM, set_cube


SIDE_CM, MASS_SCALE, NOMINAL_SHARE = (4.2, 5.8), (.4, 2.5), .2
# Cubes near these sides or weights never appear in training. Sides of 4 and 6 cm lie outside the training range.
RESERVED_SIDES_CM, SIDE_GAP_CM = (4.5, 5.5), .1
RESERVED_MASSES, MASS_GAP = (.5, 2.), .1


def training_cube(*key):
    """Scale of the side and of the mass of one training cube."""
    rng = yaw.random_state(*key, 67)
    if rng.random() < NOMINAL_SHARE:
        return 1., 1.
    while True:
        side, mass = rng.uniform(*SIDE_CM), float(np.exp(rng.uniform(*np.log(MASS_SCALE))))
        if (all(abs(side - own) > SIDE_GAP_CM for own in RESERVED_SIDES_CM)
                and all(abs(mass / own - 1) > MASS_GAP for own in RESERVED_MASSES)):
            return side / NOMINAL_SIDE_CM, mass


def vary_cube(raw, seed, friction, round_index=9):
    set_cube(raw, *training_cube(seed, round(100 * friction), round_index))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("alarm-collect", "alarm-train", "yaw-collect", "yaw-train"))
    parser.add_argument("--source", type=Path, default=Path("runs/yaw-dose-v1"))
    parser.add_argument("--pilot", type=Path, default=Path("results/touch-loop-pilot-v1"))
    parser.add_argument("--maneuver", type=Path, default=Path("results/catch-resume-confirmation-v1/maneuver.json"))
    parser.add_argument("--previous", type=Path, default=Path("results/touch-alarm-confirmation-v1"))
    parser.add_argument("--alarm", type=Path, default=Path("runs/varied-cubes-v1/alarm"))
    parser.add_argument("--yaw", type=Path, default=Path("runs/varied-cubes-v1/yaw"))
    parser.add_argument("--estimator", type=Path, default=Path("results/estimated-yaw-v1/yaw-estimator.pt"),
                        help="Drives the hand while data is collected")
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    own, step = args.phase.split("-")
    args.output = args.alarm if own == "alarm" else args.yaw
    module = alarm if own == "alarm" else yaw
    module.collect(args, vary_cube) if step == "collect" else module.train(args)


if __name__ == "__main__":
    main()
