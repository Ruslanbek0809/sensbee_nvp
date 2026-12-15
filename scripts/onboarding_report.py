#!/usr/bin/env python3
# Build the descriptive map for one network and test period from explicit harness run directories.
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.onboarding import tables, write_report  # noqa: E402
from benchmark.onboarding_inputs import load_inputs  # noqa: E402
from benchmark.tasks import TASK_SETS, task_set  # noqa: E402


# Input verification and pairing must succeed before a new output directory is created.
def main() -> None:
    parser = argparse.ArgumentParser(description="Build one paired onboarding map from stored forecasts.")
    parser.add_argument("--task-set", choices=TASK_SETS, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    records, metrics, forecasts, inputs = load_inputs(args.runs, args.snapshot, args.task_set)
    tasks, notes = task_set(args.task_set, args.snapshot)
    output = tables(args.snapshot, tasks, records, metrics, forecasts)
    print(write_report(args.out, args.task_set, notes, inputs, *output))


if __name__ == "__main__":
    main()
