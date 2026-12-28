#!/usr/bin/env python3
# Runs the benchmark harness on a frozen snapshot.
#
# --dry-run lists the forecast origins per sensor (valid, and why the others are not) and writes nothing.
# With --contexts, the validity rule also covers those context lengths, as in a run.
# --task-set picks the tasks (benchmark/tasks.py): "october" (default, TASKS), "january", built from the snapshot
# with the January hall rules (P1), or "external" (the DWD stations of an external-<until> snapshot,
# scripts/snapshot_external.py), or "external_january" (the same stations on the January period). The two January sets
# need --outages, the dated outage file (benchmark/tasks.py:load_outages), for every run. A dry run works without it and
# lists the halls' long silences in usually open hours, the candidates for that file. The January notes (hall reopenings, season ends, windows, sensors left out) are printed.
#
# Without --dry-run, one forecaster runs over the tasks. It writes raw forecasts, metrics and a run manifest to a new
# folder under --out. Then it prints the mean metrics per sensor, context and horizon. The forecaster is one of:
# - an in-house check forecaster (naive / seasonal naive). These are harness checks, not thesis baselines.
# - a baseline from benchmark/models (AutoGluon / statsforecast). Needs the bench venv.
# - a zero-shot foundation model (Chronos-2, Chronos-Bolt, TimesFM 2.5, TiRex, Toto). Needs the bench venv and the
#   downloaded weights. Moirai-2 runs in venv-moirai.
# - a trained model, fitted per sensor on the data before the period. Needs the bench venv.
#   Tuned trained models (Phase 6a) are "<model>_tuned_<config>"; their calendar inputs come with --covariates
#   (cal for the halls, sun for the weather stations, cal_parking for parking).
#   Fine-tuned Chronos-2 (Phase 6a, 6a.7) is "chronos2_ft_tuned_<config>"; --pooled fits one model per sensor kind.
# - LLMTime with a local LLM. Needs the bench venv and the weights.
# - the LLM context arm with Qwen3-14B (qwen3_d0, qwen3_tuned_d1, qwen3_tuned_d2), on Stützerbach and Eishalle only.
#   Needs the bench venv, the weights and a CUDA GPU.
#
# A model runs on its default lengths unless --contexts explicitly selects default or extra lengths.
# --target-days simulates a new weather station with Chronos-2 on a 28-day grid. Only its target history
# is shortened, before any filling. The default sensors in this mode are the task set's weather stations.
# --origin-stride k evaluates every k-th valid origin.
# There is no network access. The run reads only the snapshot. Set HF_HUB_OFFLINE=1 so model weights come only from
# the local cache.
#
# --covariates <set> (benchmark/covariates.py) runs a model that accepts the set's covariate kinds, on sensors of the
# set's kind. The run's model name becomes "<model>+<set>".
# A "0 when closed" model (MASKED) needs --mask-threshold and a set with the opening profile (cal_open).
# Its run is named "<model>_t<threshold>+<set>".
# --band-factor <c> widens every quantile around the median by c (benchmark/bands.py, the service bands). The run
# name gets "_w<c>" at the end.
#
# Usage (from sensbee_nvp/):
#   venv/bin/python scripts/run_harness.py --snapshot ../../benchmark_data/snapshots/sensbee-2026-10-01 --dry-run
#   venv/bin/python scripts/run_harness.py --snapshot <dir> --dry-run --contexts 1 2 7 14 28 56 85 169
#   venv/bin/python scripts/run_harness.py --snapshot <january snapshot> --task-set january --dry-run
#   venv/bin/python scripts/run_harness.py --snapshot ../../benchmark_data/snapshots/external-2026-10-01 \
#       --task-set external --dry-run
#   venv/bin/python scripts/run_harness.py --snapshot <dir> --out <dir> --model seasonal_naive_96
#   venv/bin/python scripts/run_harness.py --snapshot <dir> --out <dir> --model seasonal_naive_672 --contexts 28
#   venv/bin/python scripts/run_harness.py --snapshot <dir> --out <dir> --model naive --origin-stride 7
#   venv-bench/bin/python scripts/run_harness.py --snapshot <dir> --out <dir> --model ag_ets
#   HF_HUB_OFFLINE=1 venv-bench/bin/python scripts/run_harness.py --snapshot <dir> --out <dir> --model chronos2
#   HF_HUB_OFFLINE=1 venv-bench/bin/python scripts/run_harness.py --snapshot <dir> --out <dir> --model chronos_bolt_base
#   HF_HUB_OFFLINE=1 venv-bench/bin/python scripts/run_harness.py --snapshot <dir> --out <dir> --model timesfm25
#   HF_HUB_OFFLINE=1 venv-bench/bin/python scripts/run_harness.py --snapshot <dir> --out <dir> --model tirex
#   HF_HUB_OFFLINE=1 venv-bench/bin/python scripts/run_harness.py --snapshot <dir> --out <dir> --model toto
#   HF_HUB_OFFLINE=1 venv-moirai/bin/python scripts/run_harness.py --snapshot <dir> --out <dir> --model moirai2_small
#   HF_HUB_OFFLINE=1 venv-bench/bin/python scripts/run_harness.py --snapshot <dir> --out <dir> --model llmtime_mistral7b \
#       --sensors STUTZERBACH_WEATHER_STATION EISHALLE --origin-stride 7

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from benchmark.bands import widened_forecaster  # noqa: E402
from benchmark.covariates import COVARIATE_SETS  # noqa: E402
from benchmark.diagnostics import stream_silences  # noqa: E402
from benchmark.metrics import METRICS  # noqa: E402
from benchmark.models import (  # noqa: E402
    BASELINES, CONTEXT_LLM, FINETUNED, LLMTIME, MASKED, TRAINED, TUNED, ZERO_SHOT, library_versions,
)
from benchmark.models.chronos_models import short_target_forecaster  # noqa: E402
from benchmark.runner import CHECK_FORECASTERS, SHORT_TARGET_DAYS, run, short_target_recipe  # noqa: E402
from benchmark.snapshot import load_snapshot  # noqa: E402
from benchmark.tasks import (  # noqa: E402
    CONTEXT_DAYS, LATER_SETS, TASK_SETS, SensorTask, origin_table, period_bounds, target_series, task_set,
    read_outages, validity_context_days,
)

INVALID_REASONS = ("excluded", "short_history", "target_gap", "recent_gap", "low_coverage")


# One row per sensor:
# - the candidate origins of the period, and how many are valid;
# - the count per reason for the invalid ones;
# - the lowest 7-day context coverage among the valid origins (and of the longest checked context);
# - how many valid origins have an exclusion inside their context.
# tasks: the task set's tasks of the listed sensors. context_days: context lengths checked on top of CONTEXT_DAYS, as
# in a run.
def dry_run(snapshot_dir: Path, tasks: dict[str, SensorTask], period: str,
            context_days: tuple[Optional[int], ...] = ()) -> pd.DataFrame:
    frames = load_snapshot(snapshot_dir)
    longest = max(validity_context_days(context_days))
    rows = []
    for name, task in tasks.items():
        table = origin_table(target_series(frames[name], task), task, period, context_days)
        valid = table[table["valid"]]
        rows.append({
            "sensor": name,
            "secondary": task.secondary,
            "candidates": len(table),
            "valid": len(valid),
            **{reason: int((table["reason"] == reason).sum()) for reason in INVALID_REASONS},
            "min_coverage_7d": valid["coverage_7d"].min(),
            f"min_coverage_{longest}d": valid[f"coverage_{longest}d"].min(),
            "exclusion_in_context": int(valid["exclusion_in_context"].sum()),
        })
    return pd.DataFrame(rows)


# The unlisted long silences of each hall in the period, printed as JSON lines to stderr. Returns how many there are.
def warn_silences(snapshot_dir: Path, tasks: dict[str, SensorTask], period: str) -> int:
    frames, count = load_snapshot(snapshot_dir), 0
    for name, task in tasks.items():
        if task.kind == "visitors":
            table = stream_silences(frames[name], task, *period_bounds(task, period))
            for row in table[~table["listed"].astype(bool)].itertuples():
                count += 1
                print(json.dumps({"unlisted_silence": name, "start": str(row.start), "end": str(row.end),
                                  "hours": row.hours, "usually_open_slots": row.open_slots}), file=sys.stderr)
    return count


# Include empty months and the complete ordered candidate fingerprint.
def seasonal_calendar(snapshot: Path, tasks: dict, days: tuple) -> None:
    from hashlib import sha256

    frames = load_snapshot(snapshot)
    for sensor, task in tasks.items():
        table = origin_table(target_series(frames[sensor], task), task, "test", days)
        local = table.origin.dt.tz_localize("UTC").dt.tz_convert("Europe/Berlin")
        print(sensor, sha256(table.to_csv(index=False).encode()).hexdigest())
        for month, rows in table.groupby(local.dt.strftime("%Y-%m")):
            print(month, len(rows), int(rows.valid.sum()), local[rows.index][rows.valid].dt.date.nunique(),
                  json.dumps(rows.reason.value_counts().to_dict(), sort_keys=True))


# Mean metrics per sensor, context and horizon over the origins that did not fail, with the origin counts.
# Every cell is shown, including one where all origins failed. Contexts keep the order of the run.
def summarize(run_dir: Path) -> pd.DataFrame:
    metrics = pd.read_csv(run_dir / "metrics.csv")
    metrics["context"] = pd.Categorical(metrics["context"], categories=list(dict.fromkeys(metrics["context"])))
    keys = ["sensor", "context", "horizon_steps"]
    ok = metrics[metrics["status"] != "failed"]
    every_cell = metrics.groupby(keys, observed=True).size().index
    summary = ok.groupby(keys, observed=True)[list(METRICS)].mean().reindex(every_cell)
    summary["n_origins"] = ok.groupby(keys, observed=True).size()
    summary["failed"] = metrics[metrics["status"] == "failed"].groupby(keys, observed=True).size()
    return summary.fillna({"n_origins": 0, "failed": 0})


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark harness on a frozen snapshot (no network)")
    parser.add_argument("--snapshot", type=Path, required=True, help="snapshot folder (with manifest.json)")
    parser.add_argument("--out", type=Path, help="parent folder; a new <run id> folder is created (not for --dry-run)")
    parser.add_argument("--model", choices=[*CHECK_FORECASTERS, *BASELINES, *ZERO_SHOT, *TRAINED, *TUNED, *FINETUNED,
                                            *LLMTIME, *CONTEXT_LLM, *MASKED],
                        help="check forecaster, baseline, zero-shot, trained, fine-tuned, LLMTime or LLM context model")
    parser.add_argument("--dry-run", action="store_true", help="list the origins per sensor and write nothing")
    parser.add_argument("--task-set", choices=(*TASK_SETS, "seasons"), default="october",
                        help="the tasks: october (TASKS), january (built from the snapshot, hall rules P1), "
                             "external (the DWD stations) or external_january")
    parser.add_argument("--outages", type=Path, help="outage file of a January snapshot (required for its runs)")
    parser.add_argument("--sensors", nargs="+", help="default: every sensor of the task set")
    parser.add_argument("--period", choices=["test", "validation"], default="test")
    parser.add_argument("--contexts", nargs="+",
                        help="context lengths in days, or 'all' for the whole history before each origin "
                             "(default: all of CONTEXT_DAYS, or a model's default lengths)")
    parser.add_argument("--target-days", type=int, choices=SHORT_TARGET_DAYS,
                        help="visible target history for weather stations (--model chronos2 --contexts 28)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--origin-stride", type=int, default=1, help="evaluate every k-th valid origin (default 1)")
    parser.add_argument("--covariates", choices=list(COVARIATE_SETS),
                        help="covariate set (only for models that accept its kinds, on sensors of its kind)")
    parser.add_argument("--mask-threshold", type=float,
                        help="'0 when closed' models: forecast 0 where the opening profile is below this share")
    parser.add_argument("--band-factor", type=float,
                        help="widen every quantile around the median by this factor (>= 1; the service bands)")
    parser.add_argument("--pooled", action="store_true",
                        help="trained models: one fit per sensor kind on all its sensors' data (run name + '_pooled')")
    args = parser.parse_args()
    requested = None if args.contexts is None else tuple(None if c == "all" else int(c) for c in args.contexts)
    models = {**BASELINES, **ZERO_SHOT, **TRAINED, **TUNED, **FINETUNED, **LLMTIME, **CONTEXT_LLM, **MASKED}
    if args.model in CONTEXT_LLM and args.band_factor is not None:
        parser.error("--band-factor doesn't apply to the LLM context models, which give point forecasts")
    if args.target_days is not None:
        if args.model != "chronos2":
            parser.error("--target-days requires --model chronos2")
        if args.pooled or args.band_factor is not None or args.mask_threshold is not None:
            parser.error("--target-days excludes pooling, widening and masking")
    if args.model in models and requested is not None:
        baseline = models[args.model]
        allowed = baseline.contexts + baseline.extra_contexts
        if not set(requested) <= set(allowed):
            parser.error(f"{args.model} runs only on contexts {sorted(allowed)} (days)")
    later = args.task_set in LATER_SETS
    if later and args.outages is None and not args.dry_run:
        parser.error(f"--task-set {args.task_set} needs --outages (a file with an empty list if there are none)")
    try:
        if args.outages is not None:
            args.outages = read_outages(args.outages)
        tasks, notes = task_set(args.task_set, args.snapshot, args.outages)
    except ValueError as exc:
        parser.error(str(exc))
    if notes:
        print(json.dumps(notes, indent=2), file=sys.stderr)
    sensors = list(tasks) if args.sensors is None else args.sensors
    missing = [sensor for sensor in sensors if sensor not in tasks]
    if missing:
        parser.error(f"{missing} are not in the {args.task_set} task set (notes: {[notes.get(s) for s in missing]})")
    if args.target_days is not None and args.sensors is None:
        sensors = [sensor for sensor in sensors if tasks[sensor].kind == "regular"]
    if args.task_set == "seasons":
        from benchmark.tasks import check_season_output, season_jobs

        jobs = season_jobs(tasks)
        recipe = args.model
        if args.mask_threshold == 0.3:
            recipe = f"{recipe}_t0.3"
        if args.covariates:
            recipe = f"{recipe}+{args.covariates}"
        if (args.period != "test" or args.seed or args.origin_stride != 1 or args.pooled
                or args.target_days is not None or args.band_factor is not None
                or args.mask_threshold not in (None, 0.3) or len(set(sensors)) != len(sensors)
                or requested not in [days for _, days in jobs.values()]
                or (recipe is not None and (not args.sensors or jobs.get(recipe) != (tuple(sensors), requested)))):
            parser.error("invalid seasonal job")
        if args.dry_run:
            seasonal_calendar(args.snapshot, {s: tasks[s] for s in sensors}, requested)
            return
        if args.out is not None:
            try:
                args.out = check_season_output(args.out, args.snapshot)
            except ValueError as exc:
                parser.error(str(exc))
    tasks = {sensor: tasks[sensor] for sensor in sensors}
    name = args.model
    if args.target_days is not None:
        try:
            name, short_params = short_target_recipe(args.target_days, requested, tasks, args.task_set, args.covariates)
        except ValueError as exc:
            parser.error(str(exc))

    if later:
        warn_silences(args.snapshot, tasks, args.period)
    if args.dry_run:
        print(dry_run(args.snapshot, tasks, args.period, requested or ()).to_string(index=False))
        return
    if args.out is None or args.model is None:
        parser.error("--out and --model are required unless --dry-run")
    model_info, forecaster, trainer = {}, None, None
    if (args.model in MASKED) != (args.mask_threshold is not None):
        parser.error("--mask-threshold goes with a MASKED model, and every MASKED model needs it")
    if args.model in MASKED:
        name = f"{args.model}_t{args.mask_threshold:g}"
    needed = models[args.model].covariate_groups if args.model in models else ()
    groups = () if args.covariates is None else COVARIATE_SETS[args.covariates].groups
    if not set(needed) <= set(groups):
        parser.error(f"{args.model} needs a covariate set with the groups {list(needed)}")
    if args.covariates is not None:
        spec = COVARIATE_SETS[args.covariates]
        accepted = models[args.model].covariate_kinds if args.model in models else ()
        if not set(spec.column_kinds) <= set(accepted):
            parser.error(f"{args.model} accepts covariate kinds {list(accepted)}, the set {args.covariates} needs "
                         f"{list(spec.column_kinds)}")
        if args.target_days is None:
            name = f"{name}+{args.covariates}"
    if args.model in models:
        baseline = models[args.model]
        contexts = baseline.contexts if requested is None else requested
        built, params = baseline.build(args.mask_threshold) if args.model in MASKED else baseline.build()
        if args.target_days is not None:
            built = short_target_forecaster(built, args.target_days)
            params = {**params, **short_params}
        if baseline.trained:
            trainer = built
        else:
            forecaster = built
        model_info = library_versions()
    else:
        forecaster, params = CHECK_FORECASTERS[args.model]
        contexts = requested or CONTEXT_DAYS
    if args.pooled:
        if trainer is None or args.covariates is not None:
            parser.error("--pooled needs a trained model and no --covariates")
        name = f"{name}_pooled"
    if args.band_factor is not None:
        if forecaster is None or args.band_factor < 1:
            parser.error("--band-factor needs a forecaster (not a trained model) and a factor >= 1")
        forecaster = widened_forecaster(forecaster, args.band_factor)
        # base_model: the report tests a widened run against its raw run
        params = {**params, "band_factor": args.band_factor, "base_model": name}
        name = f"{name}_w{args.band_factor:g}"
    run_dir = run(forecaster, name, args.snapshot, args.out, tasks=tasks,
                  period=args.period, context_days=contexts, seed=args.seed, model_params=params,
                  model_info=model_info, trainer=trainer, origin_stride=args.origin_stride,
                  covariates=args.covariates, pooled=args.pooled, task_set=args.task_set,
                  target_days=args.target_days, outages=args.outages)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(summarize(run_dir).round(4).to_string())
    print(f"RUN WRITTEN to {run_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
