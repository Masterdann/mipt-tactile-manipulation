"""Collect fresh nominal cohorts for evaluating fused alarm coverage."""

from pathlib import Path

from collect_gradual_feasibility import main

SPLITS = {"calibration": tuple(range(8400, 8528)), "test": tuple(range(8600, 8984))}


if __name__ == "__main__":
    main(splits=SPLITS, default_output=Path("runs/fused-coverage-data-v1"))
