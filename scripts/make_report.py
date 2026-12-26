#!/usr/bin/env python3
# --neighbours solar reads one October population and --bundle (the locked historical comparison CSV).
# --neighbours padded reads both networks in --runs, --snapshot for the selected task set and --peer-snapshot
# for the other. --padded-lock is a trusted JSON inventory with commit and runs (run ID to four file hashes).
# Builds the baseline report (benchmark/report.py) from harness run folders.
# It writes these tables, plus summary.md:
# - per-cell means, relative errors and skill against the reference;
# - Diebold-Mariano tests;
# - failures and negative-quantile shares;
# - the clipped visitor sensitivity table.
# It reads only the run folders and writes a new folder under --out.
# It needs the bench venv (statsmodels for the DM tests).
# --common-origins builds every table on the (sensor, origin) pairs that all runs evaluated.
# Example: a model run on an origin subset, compared with the others on exactly those origins.
# Mistral instead requires --snapshot and --f4-calendar with the approved ordered CSV. Only its F4 comparison
# uses that calendar. f4_paired.csv and f4_relative.csv include the 14-day sensitivity and 28-day reference.
# --fx uses only the fixed October DWD family on common origins. Otherwise the defaults are added
# (benchmark.report.default_families, 28-day context); --test adds one chosen on validation, e.g. F5 or F7.
# --snapshot gives the halls' open-slot coverage (COV80_open).
# --task-set names the runs' tasks (benchmark/tasks.py; default october): the sensor groups and the open-slot halls.
# "january" is built from --snapshot (the January snapshot), so it needs it. It must be the runs' own task set
# (run.json "task_set"; runs without one used october).
# --as NAME RUN... reports several runs (disjoint sensors) as one model NAME, e.g. a tuned model whose config was
# picked per sensor; those runs needn't be listed under --runs again. Runs of one config with different seeds merged
# this way are averaged per origin over the seeds.
# --picks NAME PICKS_CSV RUN... reports the runs as one model NAME, each keeping only the sensors whose validation pick
# (scripts/select_on_validation.py output) is its config: a pooled run's other sensors enter no table. Seeds of one
# config are averaged as with --as.
#
# Usage (from sensbee_nvp/):
#   venv-bench/bin/python scripts/make_report.py --runs ../../benchmark_data/results/<run>... \
#       --out ../../benchmark_data/reports
#   venv-bench/bin/python scripts/make_report.py --runs <subset run> <other runs>... --out <dir> --common-origins
#   venv-bench/bin/python scripts/make_report.py --runs <runs>... --out <dir> \
#       --snapshot ../../benchmark_data/snapshots/sensbee-2026-10-01 --test F5 mask0_chronos2_recent_t0.3@28d chronos2@28d
#   venv-bench/bin/python scripts/make_report.py --runs <runs>... --out <dir> \
#       --picks chronos2_ft_tuned <picks_chronos2_ft.csv> <seed runs of every picked config>... \
#       --test F7 chronos2_ft_tuned@28d chronos2@28d

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.models import LLMTIME, REFERENCE, ZERO_SHOT  # noqa: E402
from benchmark.report import FamilyTest, default_families, load_runs, make_report, picked_runs  # noqa: E402
from benchmark.tasks import LATER_SETS, TASK_SETS, read_outages, task_set  # noqa: E402


# "model@28d" → ("model", "28d").
def _model_context(text: str) -> tuple[str, str]:
    model, _, context = text.rpartition("@")
    if not model or not context.endswith("d"):
        raise argparse.ArgumentTypeError(f"EXPECTED MODEL@<days>d, GOT {text}")
    return model, context


# Dispatch explicit neighbour modes separately from ordinary and FX reporting.
def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline report from harness runs (no network)")
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="run folders (one per model)")
    parser.add_argument("--out", type=Path, required=True, help="parent folder; a new <UTC>_report folder is created")
    parser.add_argument("--common-origins", action="store_true",
                        help="only the (sensor, origin) pairs that every run evaluated")
    parser.add_argument("--snapshot", type=Path, help="the runs' snapshot, for the halls' open-slot coverage")
    parser.add_argument("--task-set", choices=(*TASK_SETS, "seasons"),
                        help="the runs' task set (all but october require --snapshot)")
    parser.add_argument("--outages", type=Path, help="the outage file the January runs used")
    parser.add_argument("--fx", action="store_true",
                        help="only the planned DWD test family (external or external_january, --common-origins)")
    parser.add_argument("--as", dest="aliases", nargs="+", action="append", default=[], metavar="NAME RUN",
                        help="report the following run folders as one model NAME (repeatable)")
    parser.add_argument("--picks", nargs="+", action="append", default=[], metavar="NAME PICKS_CSV RUN",
                        help="report the run folders as one model NAME, each keeping only the sensors that picked its "
                             "config in PICKS_CSV (repeatable)")
    parser.add_argument("--test", nargs=3, action="append", default=[], metavar=("FAMILY", "MODEL@CTX", "AGAINST@CTX"),
                        help="an extra family test chosen on validation (repeatable)")
    parser.add_argument("--neighbours", choices=("solar", "padded"), help="fixed weather comparisons")
    parser.add_argument("--bundle", type=Path, help="historical comparison_long.csv for the October solar mode")
    parser.add_argument("--peer-snapshot", type=Path, help="the other network's snapshot for the full padding gate")
    parser.add_argument("--peer-outages", type=Path, help="the other network's outage file (January)")
    parser.add_argument("--padded-lock", type=Path, help="verified release inventory (padded mode, and every January neighbour report)")
    parser.add_argument("--f4-calendar", type=Path, help="locked sensor, valid_position and origin_utc CSV for Mistral")
    args = parser.parse_args()
    if args.f4_calendar and (args.task_set not in (None, "october", "january") or args.neighbours or args.fx):
        parser.error("--f4-calendar is only for October and January Mistral comparisons")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.task_set == "seasons":
        if (not args.snapshot or not args.peer_snapshot or args.neighbours or args.bundle or args.padded_lock
                or args.common_origins or args.fx or args.test or args.aliases or args.picks):
            parser.error("seasons requires both snapshots and no other report switches")
        from benchmark.seasons import build
        print(build(args.snapshot, args.peer_snapshot, args.runs, args.out))
        return
    if args.neighbours:
        later = args.task_set in LATER_SETS
        if (args.task_set not in TASK_SETS or not args.snapshot or args.common_origins
                or args.fx or args.test or args.aliases or args.picks):
            parser.error("--neighbours requires an explicit task set and snapshot without generic report options")
        if later != (args.outages is not None):
            parser.error("--outages goes with a January task set, and every January neighbour report needs it")
        if args.neighbours == "solar" and (args.peer_snapshot or args.peer_outages or later == bool(args.bundle)
                                           or later != bool(args.padded_lock)):
            parser.error("solar requires --bundle for October and --padded-lock for January, without padded options")
        if args.neighbours == "padded" and (args.bundle or not args.peer_snapshot or not args.padded_lock):
            parser.error("padded requires --peer-snapshot and --padded-lock without --bundle")
        if args.neighbours == "padded" and later != (args.peer_outages is not None):
            parser.error("--peer-outages goes with the January padded mode")
        from benchmark.neighbours import build
        directory = build(args.runs, args.out, args.snapshot, args.task_set, args.neighbours,
                          args.bundle, args.peer_snapshot, args.padded_lock, args.outages, args.peer_outages)
        print((directory / "summary.md").read_text())
        print(f"REPORT WRITTEN to {directory}", file=sys.stderr)
        return
    if args.bundle or args.peer_snapshot or args.padded_lock or args.peer_outages:
        parser.error("neighbour inputs require --neighbours")
    args.task_set = args.task_set or "october"
    if args.task_set != "october" and args.snapshot is None:
        parser.error(f"--task-set {args.task_set} requires --snapshot")
    if (args.task_set in LATER_SETS) != (args.outages is not None):
        parser.error("--outages goes with a January task set, and every January report needs it")
    january = args.task_set == "january"
    if january and (args.test or args.common_origins):
        parser.error("the January families are fixed: no --test and no --common-origins")
    if args.fx and (args.task_set not in ("external", "external_january") or not args.common_origins or args.test or args.aliases or args.picks):
        parser.error("--fx requires external and --common-origins without --test, --as or --picks")
    if args.outages is not None:
        args.outages = read_outages(args.outages)
    tasks, _ = task_set(args.task_set, args.snapshot, args.outages)
    if any(len(group) < 2 for group in args.aliases):
        parser.error("--as needs a NAME and at least one run folder")
    if any(len(group) < 3 for group in args.picks):
        parser.error("--picks needs a NAME, a picks file and at least one run folder")
    aliases = {str(run): group[0] for group in args.aliases for run in group[1:]}
    runs = [*args.runs, *[Path(run) for group in args.aliases for run in group[1:]]]
    sensors, picks = {}, {}
    for name, picks_csv, *picked in args.picks:
        picked_aliases, picked_sensors = picked_runs(Path(picks_csv), name, [Path(run) for run in picked])
        aliases.update(picked_aliases)
        sensors.update(picked_sensors)
        picks[name] = Path(picks_csv)
        runs += [Path(run) for run in picked]
    families = None
    if not args.fx:
        records, _ = load_runs(runs, aliases, sensors)
        run_set = next(iter(records.values()))["task_set"]  # load_runs refuses runs of different task sets
        if run_set != args.task_set:
            parser.error(f"the runs are of task set {run_set}, not {args.task_set}: give --task-set {run_set}")
        if not january:
            families = default_families(set(records), REFERENCE, {m: b.contexts for m, b in ZERO_SHOT.items()},
                                        {m: b.contexts for m, b in LLMTIME.items()})
            families += [FamilyTest(family, *_model_context(model), *_model_context(against))
                         for family, model, against in args.test]
    report_dir = make_report(runs, args.out, REFERENCE, tasks=tasks, common=args.common_origins, families=families,
                             snapshot_dir=args.snapshot, aliases=aliases, sensors=sensors, picks=picks, fx=args.fx,
                             january=january, outages=args.outages, f4_calendar=args.f4_calendar)
    print((report_dir / "summary.md").read_text())
    print(f"REPORT WRITTEN to {report_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
