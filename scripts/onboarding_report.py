#!/usr/bin/env python3
# Build the descriptive map for one network and test period from explicit harness run directories.
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.onboarding import tables, write_report  # noqa: E402
from benchmark.onboarding_inputs import load_inputs  # noqa: E402
from benchmark.tasks import LATER_SETS, TASK_SETS, read_outages, task_set  # noqa: E402


# Input verification and pairing must succeed before a new output directory is created.
def main() -> None:
    parser = argparse.ArgumentParser(description="Build one paired onboarding map from stored forecasts.")
    parser.add_argument("--task-set", choices=TASK_SETS, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--outages", type=Path, help="the outage file of a January task set")
    args = parser.parse_args()
    if (args.task_set in LATER_SETS) != (args.outages is not None):
        parser.error("--outages goes with a January task set, and every January map needs it")
    logging.basicConfig(level=logging.INFO)
    if args.outages is not None:
        args.outages = read_outages(args.outages)
    records, metrics, forecasts, inputs = load_inputs(args.runs, args.snapshot, args.task_set, args.outages)
    tasks, notes = task_set(args.task_set, args.snapshot, args.outages)
    output = tables(args.snapshot, tasks, records, metrics, forecasts)
    print(write_report(args.out, args.task_set, notes, inputs, *output))


if __name__ == "__main__":
    main()
