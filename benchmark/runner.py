# Runs one forecaster over the benchmark tasks of a frozen snapshot.
# The raw results go to a new folder that is never overwritten:
# - forecasts.csv.gz: every valid origin, step and quantile with the true value;
# - metrics.csv: per origin and horizon;
# - origins.csv: every candidate origin with its validity;
# - run.json: snapshot, task set, tasks, model, seed, code commit, versions, counts.
#
# Forecaster contract: f(contexts, horizon, levels, seed) -> (quantiles [n, horizon, levels], status per origin).
# - The status is "ok" or "fallback". The forecaster reports its own fallbacks.
# - Batch items are independent. A forecast may use only its own context.
#   So there is no cross-series learning across origins, whose contexts hold earlier origins' targets.
# - All contexts of one call have the same length. The runner splits a batch by length (only "all history" contexts
#   differ), so an adapter never has to pad.
# - An origin is "failed" when the forecaster raises (the runner then retries the origins one by one), returns the
#   wrong shape, or returns NaN or inf.
# - Crossing quantiles are counted, then sorted for every model, so scores don't depend on which adapter sorts.
#
# Trained models: instead of a forecaster, run() takes a trainer(sensor, items, seed) -> (forecaster, fit info).
# - It is called once per sensor with tasks.training_items() before the start of the run's period (the cutoff).
#   So a fitted model never sees data at or after the period start.
# - The forecaster it returns is used for every origin and context of that sensor (one frozen model per sensor and
#   period).
# - A trainer that raises, or whose fit info isn't plain JSON (numpy scalars are converted), fails all origins of that
#   sensor.
# origin_stride=k keeps every k-th valid origin per sensor (a fixed subset for expensive models).
# A forecaster may have a drain_diagnostics() method that returns plain counts (e.g. LLMTime's filtered samples) and
# resets them. The runner calls it after each sensor and records the result in counts[sensor]["diagnostics"].
# Pooled fits (Phase 6a, 6a.7): with pooled=True, the trainer is called once per sensor kind of the run (e.g. the 3
# weather stations together) with the training items of all those sensors, each cut at the kind's earliest period
# start ("Pooling" in the thesis evaluation rules). That one model then forecasts every sensor of the kind.
# Covariates (Phase 4): with covariates=<set name> (benchmark/covariates.py), the forecaster is called with
# covariates=[one DataFrame per context: its timestamps plus the HORIZON steps from the origin].
# The neighbour stations of a "stations" set are all weather stations of the run's task set (tasks.set_stations), not
# only the run's own tasks.
# These frames are built only by covariates.covariate_window(), which hides the future of past-only columns.
# A trainer is called with covariates=<the known columns before the cutoff>.
# Without covariates the calls are unchanged.
# Text prompts (Phase E): a forecaster with a prompt_arm attribute gets covariates=[one chat prompt per context], built
# by context_prompts.build_messages(), which hides everything from the origin on. It runs on 14-day contexts only.
# The prompt may summarize the 28 days before the origin, which every valid origin has.

import dataclasses
import json
import logging
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from benchmark import context_prompts
from benchmark import covariates as cov
from benchmark.metrics import METRICS, seasonal_scale, window_metrics
from benchmark.snapshot import (
    BUCKET_FREQ, BUCKETS_PER_DAY, MANIFEST_NAME, TIME_FORMAT, bucket_15min, git_state, load_snapshot, sha256_file,
    write_raw_csv,
)
from benchmark.tasks import (
    CLOSURE_GAP_BUCKETS, CONTEXT_DAYS, GUARD, HORIZON, MIN_CONTEXT_COVERAGE, MIN_TRAIN_DAYS, ORIGIN_FREQ,
    QUANTILE_LEVELS, REPORT_STEPS, SCALE_DAYS, SEASON, TASKS, VALIDATION_DAYS, SensorTask, context_window,
    origin_table, period_bounds, scale_history, set_stations, target_series, target_window, training_items,
    LATER_SETS, OutageFile, read_outages, task_set as resolve, validity_context_days,
)

logger = logging.getLogger(__name__)

STATUSES = ("ok", "fallback")

Forecaster = Callable[[list[pd.Series], int, tuple[float, ...], int], tuple[np.ndarray, list[str]]]
Trainer = Callable[[str, list[pd.Series], int], tuple[Forecaster, dict]]


# Naive check forecaster: every step and every quantile is the last context value.
def naive_forecaster(contexts: list[pd.Series], horizon: int, levels: tuple[float, ...],
                     seed: int) -> tuple[np.ndarray, list[str]]:
    quantiles = np.stack([np.full((horizon, len(levels)), float(c.iloc[-1])) for c in contexts])
    return quantiles, ["ok"] * len(contexts)


# Seasonal-naive check forecaster with season m: the forecast repeats the last m context values, the same for every
# quantile. It raises when a context is shorter than m (the runner then marks that origin failed).
def seasonal_naive_forecaster(m: int) -> Forecaster:
    def forecast(contexts: list[pd.Series], horizon: int, levels: tuple[float, ...],
                 seed: int) -> tuple[np.ndarray, list[str]]:
        out = []
        for context in contexts:
            if len(context) < m:
                raise ValueError(f"CONTEXT OF {len(context)} STEPS IS SHORTER THAN THE SEASON {m}")
            point = np.resize(context.to_numpy(dtype=float)[-m:], horizon)
            out.append(np.repeat(point[:, None], len(levels), axis=1))
        return np.stack(out), ["ok"] * len(contexts)
    return forecast


# Check forecasters for harness runs, not thesis baselines. They give point forecasts (all quantiles equal).
# Each entry maps a name to (forecaster, parameters recorded in run.json).
CHECK_FORECASTERS: dict[str, tuple[Forecaster, dict]] = {
    "naive": (naive_forecaster, {}),
    "seasonal_naive_96": (seasonal_naive_forecaster(96), {"season": 96}),
    "seasonal_naive_672": (seasonal_naive_forecaster(672), {"season": 672}),
}


# Marks origins with non-finite quantiles or an unknown status as failed (their quantiles become NaN).
def _check(quantiles: np.ndarray, status: list[str]) -> tuple[np.ndarray, list[str]]:
    for i in range(len(status)):
        if status[i] not in STATUSES or not np.isfinite(quantiles[i]).all():
            quantiles[i] = np.nan
            status[i] = "failed"
    return quantiles, status


# Calls the forecaster on contexts, with their covariate windows only when the run has covariates.
def _call(forecaster: Forecaster, contexts: list[pd.Series], levels: tuple[float, ...], seed: int,
          covariates: Optional[list[pd.DataFrame]]) -> tuple[np.ndarray, list[str]]:
    if covariates is None:
        return forecaster(contexts, HORIZON, levels, seed)
    return forecaster(contexts, HORIZON, levels, seed, covariates=covariates)


# Calls the forecaster on one batch and checks its output.
# Contexts of different lengths are forecast in one call per length, in their original order within each.
# Covariate windows stay paired with their contexts.
# Ordinary runs retry a broken batch one origin at a time. Seasonal runs stop at the first broken batch.
# Returns quantiles [n, HORIZON, levels] (NaN for failed origins) and the status per origin ("ok", "fallback" or
# "failed").
def _predict(forecaster: Forecaster, contexts: list[pd.Series], levels: tuple[float, ...], seed: int,
             covariates: Optional[list[pd.DataFrame]] = None, *, retry: bool = True) -> tuple[np.ndarray, list[str]]:
    n = len(contexts)
    lengths = [len(c) for c in contexts]
    if len(set(lengths)) > 1:
        out = np.full((n, HORIZON, len(levels)), np.nan)
        statuses = ["failed"] * n
        for length in dict.fromkeys(lengths):
            group = [i for i in range(n) if lengths[i] == length]
            out[group], group_status = _predict(forecaster, [contexts[i] for i in group], levels, seed,
                                                None if covariates is None else [covariates[i] for i in group],
                                                retry=retry)
            for i, status in zip(group, group_status):
                statuses[i] = status
        return out, statuses
    try:
        quantiles, status = _call(forecaster, contexts, levels, seed, covariates)
        quantiles = np.array(quantiles, dtype=float)
        if quantiles.shape == (n, HORIZON, len(levels)) and len(status) == n:
            return _check(quantiles, list(status))
        if not retry:
            raise ValueError(f"MALFORMED BATCH RESULT {quantiles.shape} with {len(status)} statuses for {n} origins")
        logger.warning(f"MALFORMED BATCH RESULT {quantiles.shape} with {len(status)} statuses; RETRYING {n} ORIGINS")
    except Exception as exc:
        if not retry:
            raise
        logger.warning(f"BATCH FAILED ({type(exc).__name__}: {exc}); RETRYING {n} ORIGINS ONE BY ONE")
    out = np.full((n, HORIZON, len(levels)), np.nan)
    statuses = ["failed"] * n
    for i, context in enumerate(contexts):
        try:
            quantiles, status = _call(forecaster, [context], levels, seed,
                                      None if covariates is None else [covariates[i]])
            quantiles = np.array(quantiles, dtype=float)
            if quantiles.shape == (1, HORIZON, len(levels)) and len(status) == 1:
                quantiles, status = _check(quantiles, list(status))
                out[i], statuses[i] = quantiles[0], status[0]
        except Exception as exc:
            logger.warning(f"ORIGIN {context.index[-1] + pd.Timedelta(BUCKET_FREQ)} FAILED "
                           f"({type(exc).__name__}: {exc})")
    return out, statuses


# Long table of one batch: one row per (origin, step) with the true value and the quantiles.
def _forecast_frame(sensor: str, context: str, origins: list[pd.Timestamp], status: list[str], targets: np.ndarray,
                    quantiles: np.ndarray, levels: tuple[float, ...]) -> pd.DataFrame:
    origin_index = pd.DatetimeIndex(origins).repeat(HORIZON)
    steps = np.tile(np.arange(1, HORIZON + 1), len(origins))
    return pd.DataFrame({
        "sensor": sensor,
        "context": context,
        "origin": origin_index,
        "step": steps,
        "timestamp": origin_index + (steps - 1) * pd.Timedelta(BUCKET_FREQ),
        "status": np.repeat(status, HORIZON),
        "y": targets.reshape(-1),
        **{f"q{level:g}": quantiles[:, :, j].reshape(-1) for j, level in enumerate(levels)},
    })


# A trainer's fit info or a forecaster's diagnostics as plain JSON. Numpy scalars become Python numbers.
# Anything else that isn't JSON raises.
def _plain_json(value: object) -> object:
    def plain(item: object) -> object:
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"VALUE OF TYPE {type(item).__name__} IS NOT JSON")
    return json.loads(json.dumps(value, default=plain))


# Fits one sensor's model with the trainer on the training items before the cutoff (and the known covariates before
# it, in a covariate run). Returns:
# - the forecaster, or None when the trainer raised or returned fit info that isn't JSON (this is checked now, not
#   when run.json is written after all the forecasts);
# - the fit record for run.json: cutoff, items, steps, span, fit seconds and the trainer's info.
# With known covariates, the items start at the covariates' first row (covariates.training_covariates; pieces that
# get shorter than MIN_TRAIN_DAYS are dropped), and the steps this drops are recorded.
def _fit(trainer: Trainer, sensor: str, series: pd.Series, task: SensorTask, cutoff: pd.Timestamp,
         seed: int, covariates: Optional[pd.DataFrame] = None) -> tuple[Optional[Forecaster], dict]:
    items = training_items(series, task, cutoff)
    extra = {}
    if covariates is not None:
        before = sum(len(i) for i in items)
        items = [i.loc[covariates.index[0]:] for i in items]
        items = [i for i in items if len(i) >= MIN_TRAIN_DAYS * BUCKETS_PER_DAY]
        extra = {"covariates_from": covariates.index[0].strftime(TIME_FORMAT),
                 "steps_before_covariates": int(before - sum(len(i) for i in items))}
    return _train(trainer, sensor, items, cutoff, seed, covariates, extra)


# Calls the trainer on the given items and returns the forecaster (None when the fit failed) and the fit record.
def _train(trainer: Trainer, sensor: str, items: list[pd.Series], cutoff: pd.Timestamp, seed: int,
           covariates: Optional[pd.DataFrame] = None,
           extra: Optional[dict] = None) -> tuple[Optional[Forecaster], dict]:
    extra = extra or {}
    record = {"cutoff": cutoff.strftime(TIME_FORMAT), "items": len(items), "steps": int(sum(len(i) for i in items)),
              "first": items[0].index[0].strftime(TIME_FORMAT) if items else None,
              "last": items[-1].index[-1].strftime(TIME_FORMAT) if items else None, **extra}
    started = time.perf_counter()
    try:
        if covariates is None:
            forecaster, info = trainer(sensor, items, seed)
        else:
            forecaster, info = trainer(sensor, items, seed, covariates=covariates)
        info = _plain_json(info)
    except Exception as exc:
        logger.warning(f"FIT FAILED for {sensor} ({type(exc).__name__}: {exc}); ALL ITS ORIGINS FAIL")
        forecaster, info = None, {"error": f"{type(exc).__name__}: {exc}"}
    return forecaster, {**record, "fit_s": round(time.perf_counter() - started, 3), **info}


# One pooled fit for the run's sensors of one kind: each sensor's training items before the kind's earliest period
# start, so no sensor's period reaches the training data of another. The fit record also lists the sensors.
def _fit_pooled(trainer: Trainer, kind: str, tasks: dict[str, SensorTask], frames: dict[str, pd.DataFrame],
                period: str, seed: int) -> tuple[Optional[Forecaster], dict]:
    group = {sensor: task for sensor, task in tasks.items() if task.kind == kind}
    cutoff = min(period_bounds(task, period)[0] for task in group.values())
    items = [item for sensor, task in group.items()
             for item in training_items(target_series(frames[sensor], task), task, cutoff)]
    forecaster, record = _train(trainer, f"{kind} (pooled)", items, cutoff, seed)
    return forecaster, {**record, "pooled_sensors": sorted(group)}


SHORT_TARGET_DAYS = (1, 2, 3, 4, 5, 7, 10, 14)


# The CLI and direct runs use the same station scope, recipe and recorded identity.
def short_target_recipe(days: int, contexts: Optional[tuple[Optional[int], ...]], tasks: dict[str, SensorTask],
                        task_set: str, covariates: Optional[str]) -> tuple[str, dict]:
    if type(days) is not int or days not in SHORT_TARGET_DAYS or contexts != (28,):
        raise ValueError(f"SHORT TARGET NEEDS ONE OF {SHORT_TARGET_DAYS} DAYS AND A SINGLE 28-DAY CONTEXT")
    if covariates not in (None, "sun", "stations"):
        raise ValueError("SHORT TARGET ALLOWS ONLY SUN, STATIONS OR NO COVARIATES")
    stations = set_stations(task_set)
    if not tasks or any(sensor not in stations or task.kind != "regular" for sensor, task in tasks.items()):
        raise ValueError("SHORT TARGET NEEDS WEATHER STATIONS FROM THE SELECTED TASK SET")
    name = f"chronos2_new{days}" + (f"+{covariates}" if covariates else "")
    return name, {"base_model": "chronos2", "target_days": days, "target_masking": "mask_before_ffill_keep_grid"}


# Runs a forecaster (or, for a trained model, a trainer: see the header) over the given tasks (default: all TASKS)
# for one period and context lengths (days; None = all history before the origin).
# The results go to out_root/<run_id>. run_id defaults to "<UTC start time>_<model>".
# Origin validity covers CONTEXT_DAYS plus the run's own context lengths, so a longer context is checked too.
# With the default contexts the origins are the same as before.
# origin_stride=k evaluates every k-th valid origin.
# covariates: a covariate set name (see the header). Every task must be of the set's kind.
# pooled: one fit per sensor kind (see the header); needs a trainer, no covariates, and at least 2 sensors per kind.
# task_set: the name of the task set the tasks come from (tasks.TASK_SETS), recorded so a report can't mix sets.
# outages: the outage file the tasks were built with (tasks.task_set), recorded with its SHA-256.
# Raises FileExistsError if that folder exists. Returns the run folder.
# target_days limits the input before filling. Eligibility, scales and covariate grids keep the full history.
def run(forecaster: Optional[Forecaster], model: str, snapshot_dir: Path, out_root: Path,
        tasks: Optional[dict[str, SensorTask]] = None, period: str = "test",
        context_days: tuple[Optional[int], ...] = CONTEXT_DAYS, seed: int = 0, run_id: Optional[str] = None,
        model_params: Optional[dict] = None, model_info: Optional[dict] = None, trainer: Optional[Trainer] = None,
        origin_stride: int = 1, covariates: Optional[str] = None, pooled: bool = False,
        task_set: str = "october", target_days: Optional[int] = None, outages: Path | OutageFile | None = None) -> Path:
    if (forecaster is None) == (trainer is None):
        raise ValueError("GIVE EITHER A FORECASTER OR A TRAINER")
    if origin_stride < 1:
        raise ValueError(f"ORIGIN STRIDE {origin_stride} MUST BE AT LEAST 1")
    tasks = TASKS if tasks is None else tasks
    params = model_params or {}
    if task_set == "seasons":
        from benchmark.tasks import check_season_output, season_jobs

        roster, _ = resolve(task_set, snapshot_dir)
        if (season_jobs(roster).get(model) != (tuple(tasks), context_days)
                or any(task != roster[s] for s, task in tasks.items()) or period != "test"
                or pooled or trainer is not None or target_days is not None or seed != 0 or origin_stride != 1
                or covariates != (model.partition("+")[2] or None)):
            raise ValueError("INVALID SEASONAL RUN")
    if target_days is not None:
        name, required = short_target_recipe(target_days, context_days, tasks, task_set, covariates)
        if trainer is not None or pooled or {"band_factor", "threshold"} & params.keys():
            raise ValueError("SHORT TARGET EXCLUDES TRAINING, POOLING, WIDENING AND MASKING")
        if (model != name or type(params.get("target_days")) is not int
                or any(params.get(k) != v for k, v in required.items())):
            raise ValueError(f"SHORT TARGET NEEDS MODEL {name} AND PARAMETERS {required}")
    elif model.startswith("chronos2_new") or {"target_days", "target_masking"} & params.keys():
        raise ValueError("SHORT TARGET IDENTITY REQUIRES TARGET DAYS")
    if pooled:
        kinds = [task.kind for task in tasks.values()]
        alone = sorted({kind for kind in kinds if kinds.count(kind) < 2})
        if trainer is None or covariates is not None or alone:
            raise ValueError(f"A POOLED RUN NEEDS A TRAINER, NO COVARIATES AND 2+ SENSORS PER KIND (alone: {alone})")
    prompt_arm = getattr(forecaster, "prompt_arm", None)
    if prompt_arm is not None and (context_days != (context_prompts.HISTORY_DAYS,) or covariates is not None
                                   or target_days is not None or not set(tasks) <= set(context_prompts.SENSOR_TEXT)):
        raise ValueError(f"PROMPT ARM {prompt_arm} NEEDS THE 14-DAY CONTEXT, NO COVARIATES, THE FULL TARGET AND ONLY "
                         f"{list(context_prompts.SENSOR_TEXT)}")
    pooled_fits: dict[str, tuple[Optional[Forecaster], dict]] = {}
    spec = None if covariates is None else cov.COVARIATE_SETS[covariates]
    if spec is not None:
        wrong = sorted(sensor for sensor, task in tasks.items() if task.kind != spec.kind)
        if wrong:
            raise ValueError(f"COVARIATE SET {covariates} IS FOR {spec.kind} SENSORS, NOT {wrong}")
    started = datetime.now(timezone.utc)
    code = git_state()  # at the start: the code that runs, even if a commit happens during a long run
    run_dir = Path(out_root) / (run_id or f"{started:%Y-%m-%dT%H%M%SZ}_{model}")
    if task_set == "seasons":
        run_dir = check_season_output(run_dir, snapshot_dir)
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} EXISTS; runs are never overwritten")

    snapshot_dir = Path(snapshot_dir)
    frames = load_snapshot(snapshot_dir)
    manifest = json.loads((snapshot_dir / MANIFEST_NAME).read_text())
    if task_set in LATER_SETS:
        outages = read_outages(outages)
        roster, _ = resolve(task_set, snapshot_dir, outages, frames=frames)
        if any(roster.get(sensor) != task for sensor, task in tasks.items()):
            raise ValueError("TASKS DO NOT MATCH THE SNAPSHOT AND OUTAGE FILE")
    elif outages is not None:
        raise ValueError("ONLY JANUARY RUNS TAKE AN OUTAGE FILE")
    levels = QUANTILE_LEVELS
    forecast_frames, metric_rows, origin_frames, counts = [], [], [], {}
    for sensor, task in tasks.items():
        series = target_series(frames[sensor], task)
        table = origin_table(series, task, period, context_days)
        origin_frames.append(table.assign(sensor=sensor))
        valid = list(table.loc[table["valid"], "origin"])
        origins = valid[::origin_stride]
        scales = [seasonal_scale(scale_history(series, origin, task), SEASON) for origin in origins]
        targets = np.array([target_window(series, origin).to_numpy(dtype=float) for origin in origins]).reshape(
            len(origins), HORIZON)
        counts[sensor] = {"candidates": len(table), "valid": len(valid), "evaluated": len(origins),
                          "reasons": {reason: int(n) for reason, n in table["reason"].value_counts().items()},
                          "undefined_scale": int(np.isnan(scales).sum()), "contexts": {}}
        start, end = period_bounds(task, period)
        frame, kinds = None, {}
        if covariates is not None:
            longest = pd.Timedelta(days=max(validity_context_days(context_days)))
            frame, kinds, info = cov.build(covariates, sensor, frames, series, task, start, (start - longest, end),
                                           set_stations(task_set, snapshot_dir))
            counts[sensor]["covariates"] = {"columns": kinds,
                                            "coverage": cov.coverage(frame, kinds, start - longest, end), **info}
        sensor_forecaster = forecaster
        if trainer is not None and origins and pooled:
            if task.kind not in pooled_fits:
                pooled_fits[task.kind] = _fit_pooled(trainer, task.kind, tasks, frames, period, seed)
            sensor_forecaster, counts[sensor]["fit"] = pooled_fits[task.kind]
        elif trainer is not None and origins:
            sensor_forecaster, counts[sensor]["fit"] = _fit(
                trainer, sensor, series, task, start, seed,
                None if frame is None else cov.training_covariates(frame, kinds, start, series, task))
        for days in context_days:
            label = "all" if days is None else f"{days}d"
            steps = None if days is None else days * BUCKETS_PER_DAY
            contexts = [context_window(series, origin, steps, target_days=target_days) for origin in origins]
            windows = None if frame is None else [cov.covariate_window(frame, kinds, origin, context.index)
                                                  for origin, context in zip(origins, contexts)]
            if prompt_arm is not None:
                neighbours = {name: bucket_15min(frames[name], "temperature", "AVG")
                              for name in context_prompts.NEIGHBOURS[sensor]}
                windows = [context_prompts.build_messages(prompt_arm, sensor, origin, series, neighbours)
                           for origin in origins]
            if sensor_forecaster is not None and origins:
                quantiles, status = _predict(sensor_forecaster, contexts, levels, seed, windows,
                                             retry=task_set != "seasons")
            else:  # the fit failed, or nothing to forecast
                quantiles, status = np.full((len(origins), HORIZON, len(levels)), np.nan), ["failed"] * len(origins)
            crossings = np.any(np.diff(quantiles, axis=-1) < 0, axis=-1)
            crossed = int(crossings.sum())
            quantiles = np.sort(quantiles, axis=-1)
            counts[sensor]["contexts"][label] = {**{s: status.count(s) for s in (*STATUSES, "failed")},
                                                 "crossed_steps": crossed}
            if task_set == "seasons":
                counts[sensor]["contexts"][label]["crossed_indices"] = np.flatnonzero(crossings).tolist()
            for i, origin in enumerate(origins):
                if status[i] == "failed":
                    rows = [{"horizon_steps": h, **{name: np.nan for name in METRICS}} for h in REPORT_STEPS]
                else:
                    rows = window_metrics(targets[i], quantiles[i], levels, scales[i], REPORT_STEPS)
                for row in rows:
                    metric_rows.append({"sensor": sensor, "context": label, "origin": origin, "status": status[i],
                                        "context_steps": len(contexts[i]), "scale": scales[i], **row})
            forecast_frames.append(_forecast_frame(sensor, label, origins, status, targets, quantiles, levels))
        if hasattr(sensor_forecaster, "drain_diagnostics"):
            counts[sensor]["diagnostics"] = _plain_json(sensor_forecaster.drain_diagnostics())
        logger.info(f"RAN {model} on {sensor}: {len(valid)} of {len(table)} origins valid, {len(origins)} evaluated")

    run_dir.mkdir(parents=True)
    forecasts_sha256 = write_raw_csv(pd.concat(forecast_frames, ignore_index=True), run_dir / "forecasts.csv.gz")
    pd.DataFrame(metric_rows).to_csv(run_dir / "metrics.csv", index=False, date_format=TIME_FORMAT)
    origins_table = pd.concat(origin_frames, ignore_index=True)
    origins_table = origins_table[["sensor", *[c for c in origins_table.columns if c != "sensor"]]]
    origins_table.to_csv(run_dir / "origins.csv", index=False, date_format=TIME_FORMAT)
    finished = datetime.now(timezone.utc)
    record = {
        "run_id": run_dir.name,
        "model": model,
        "model_params": model_params or {},
        "model_info": model_info or {},
        "seed": seed,
        "snapshot": {"id": manifest["snapshot_id"], "manifest_sha256": sha256_file(snapshot_dir / MANIFEST_NAME)},
        "period": period,
        "task_set": task_set,
        "context_days": [days if days is not None else "all" for days in context_days],
        "validity_context_days": list(validity_context_days(context_days)),
        "origin_stride": origin_stride,
        "trained": trainer is not None,
        "pooled": pooled,
        "covariates": None if spec is None else {
            "set": covariates, "kind": spec.kind, "groups": list(spec.groups), "oracle": spec.oracle},
        "settings": {
            "horizon": HORIZON, "report_steps": list(REPORT_STEPS), "quantile_levels": list(levels),
            "origin_freq": ORIGIN_FREQ, "guard_hours": GUARD / pd.Timedelta("1h"),
            "min_context_coverage": MIN_CONTEXT_COVERAGE, "season": SEASON, "scale_days": SCALE_DAYS,
            "validation_days": VALIDATION_DAYS, "closure_gap_buckets": CLOSURE_GAP_BUCKETS,
            "point_forecast": "median", "crossing_quantiles": "counted, then sorted",
        },
        "tasks": {sensor: dataclasses.asdict(task) for sensor, task in tasks.items()},
        "counts": counts,
        "forecasts_sha256": forecasts_sha256,
        "code": code,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
        "platform": {"system": platform.platform(), "machine": platform.machine(), "cpus": os.cpu_count()},
        "started_utc": started.strftime("%Y-%m-%dT%H:%M:%S"),
        "finished_utc": finished.strftime("%Y-%m-%dT%H:%M:%S"),
        "runtime_s": round((finished - started).total_seconds(), 3),
    }
    if outages is not None:
        record["outages"] = {"file": outages.name, "sha256": outages.sha256}
    if task_set == "seasons":
        record["origins_sha256"] = sha256_file(run_dir / "origins.csv")
        record["metrics_sha256"] = sha256_file(run_dir / "metrics.csv")
    (run_dir / "run.json").write_text(json.dumps(record, indent=2))
    logger.info(f"RUN WRITTEN to {run_dir}")
    return run_dir
