#!/usr/bin/env python3
"""Run the full synthetic sepsis early-warning experiment.

Writes results/results.json and docs/images/*.png, prints a summary.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import run_experiment, summarise  # noqa: E402

if __name__ == "__main__":
    print(summarise(run_experiment()))
