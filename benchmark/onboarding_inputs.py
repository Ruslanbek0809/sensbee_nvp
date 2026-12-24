# Verify each original onboarding run on its own calendar before combining disjoint contexts.
# Only the three deciles used downstream survive the check. No models are built or loaded.

import gzip
import hashlib
import json
import logging
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark import covariates, tasks
from benchmark.metrics import METRICS, seasonal_scale, window_metrics
from benchmark.models import BASELINES, MASKED, ZERO_SHOT
from benchmark.models.mask_models import RECENT_PROFILE
from benchmark.snapshot import BUCKETS_PER_DAY, MANIFEST_NAME, load_snapshot, sha256_file

logger = logging.getLogger(__name__)

# Check inference settings even when a model comes from a single source. Compare all remaining
# parameters across a recipe's runs, including the per-run batch size and the runtime backend.
MODEL_SETTINGS = {
    "chronos2": {"library": "chronos-forecasting", "context_length": 8192, "cross_learning": False},
    "chronos_bolt_base": {"library": "chronos-forecasting", "model_context_length": 2048, "native_horizon": 64},
    "timesfm25": {"library": "timesfm", "model_context_length": 16256, "infer_is_positive": False,
                  "fix_quantile_crossing": False, "normalize_inputs": True, "force_flip_invariance": True,
                  "use_continuous_quantile_head": True, "torch_compile": False, "patch": 32, "output_block": 128},
    "tirex": {"library": "tirex-ts", "model_context_length": 2048, "patch": 32, "backend": "torch",
              "resample_strategy": None, "max_accelerated_rollout_steps": 1},
    "moirai2_small": {"library": "uni2ts", "patch": 16, "num_predict_token": 4, "max_seq_len": 512},
}
QUANTILES = [f"q{level:g}" for level in tasks.QUANTILE_LEVELS]
SETTINGS = {
    "horizon": tasks.HORIZON, "report_steps": list(tasks.REPORT_STEPS),
    "quantile_levels": list(tasks.QUANTILE_LEVELS), "origin_freq": tasks.ORIGIN_FREQ,
    "guard_hours": tasks.GUARD / pd.Timedelta("1h"), "min_context_coverage": tasks.MIN_CONTEXT_COVERAGE,
    "season": tasks.SEASON, "scale_days": tasks.SCALE_DAYS, "validation_days": tasks.VALIDATION_DAYS,
    "closure_gap_buckets": tasks.CLOSURE_GAP_BUCKETS, "point_forecast": "median",
    "crossing_quantiles": "counted, then sorted",
}
COMPARATORS = {"ag_naive": ("Naive", None), "ag_snaive96": ("SeasonalNaive", tasks.SEASON),
               "ag_snaive672": ("SeasonalNaive", 7 * tasks.SEASON), "ag_savg672": ("SeasonalAverage", 7 * tasks.SEASON)}

# SHA-256 of the compact sorted JSON file-to-digest map for each approved October source.
# The run.json digest binds the clean commit, snapshot, context list and complete original settings.
MOIRAI_LEGACY = "2026-10-13T140108Z_moirai2_small"
MOIRAI_GRID = "2026-12-15T031843Z_moirai2_small"
MOIRAI_LOCKS = {
    MOIRAI_LEGACY: "d7cea083ffcb1c62c7b2996a871b368ea5fa91f3a8cb871b0fb2fe1d87730542",
    MOIRAI_GRID: "7bd4823a2a18446d3153adc289ca2ab7c591136dc3b98232b9292dc923ff6c63",
}
MOIRAI_VERSIONS = {"uni2ts": "2.0.0", "jaxtyping": "0.2.38", "wadler_lindig": "0.1.7"}


# Check recipe identity independently of other runs (including recipes supplied in just one directory).
def _recipe(record: dict) -> str | None:
    name, separator, cov = record["model"].partition("+")
    masked = name in ("mask0_chronos2_t0.3", "mask0_chronos2_recent_t0.3")
    if (name not in MODEL_SETTINGS and name not in COMPARATORS and not masked or
            separator and cov not in ("cal", "cal_open", "sun", "stations")):
        raise ValueError("UNAPPROVED RECIPE")
    params = record["model_params"]
    if params.get("point_only") is not (name == "ag_savg672") or {"target_days", "band_factor"} & params.keys():
        raise ValueError("UNEXPECTED MODEL PARAMETERS")
    kind, expected = None, None
    if cov:
        spec = covariates.COVARIATE_SETS[cov]
        if spec.oracle or name not in ("chronos2", "mask0_chronos2_t0.3"):
            raise ValueError("INVALID COVARIATES")
        kind = spec.kind
        expected = {"set": cov, "groups": list(spec.groups), "kind": kind, "oracle": False}
    if record.get("covariates") != expected:
        raise ValueError("COVARIATES DIFFER FROM RECIPE")
    if name in COMPARATORS:
        model, period = COMPARATORS[name]
        hp = params["hyperparameters"]
        if (params["library"] != "autogluon.timeseries" or params["model"] != model or
                hp.get("seasonal_period") != period or hp["max_ts_length"] is not None or
                hp["use_fallback_model"] is not False):
            raise ValueError("INVALID COMPARATOR PARAMETERS")
        baseline = BASELINES[name]
    else:
        if masked:
            recent = name == "mask0_chronos2_recent_t0.3"
            if (params["threshold"] != 0.3 or params["base_model"] != "chronos2" or
                    params["rule"] != "every quantile = 0 where open_share < threshold" or
                    (params.get("profile") != RECENT_PROFILE if recent else "profile" in params) or
                    cov != ("" if recent else "cal_open")):
                raise ValueError("INVALID MASK RECIPE")
            kind = "visitors"
            baseline = MASKED[name.removesuffix("_t0.3")]
            params = params["base"]
        else:
            baseline = ZERO_SHOT[name]
        if (params["model_id"], params["revision"]) != baseline.weights[:2]:
            raise ValueError("MODEL PIN DOES NOT MATCH REGISTRY")
        config = MODEL_SETTINGS["chronos2" if masked else name]
        if (params["point_only"] is not False or params["device"] != "cpu" or params["dtype"] != "float32"
                or any(params[k] != v for k, v in config.items()) or {"target_days", "band_factor"} & params.keys()):
            raise ValueError("INVALID FORECAST PARAMETERS")
    days = record["context_days"]
    if (not days or any(type(d) is not int for d in days) or len(set(days)) != len(days) or
            not set(days) <= set(baseline.contexts + baseline.extra_contexts)):
        raise ValueError("INVALID CONTEXT DAYS")
    return kind


# Historical October runs precede task sets and some fields. Only infer defaults supported by the complete grid.
def _metadata(record: dict, snapshot: dict, task_set: str, roster: dict) -> None:
    code = record["code"]
    if code["dirty"] is not False or code["repo"] != "sensbee_nvp" or not re.fullmatch("[0-9a-f]{40}", code["commit"]):
        raise ValueError("CLEAN COMMIT REQUIRED")
    if record["snapshot"] != snapshot or record.get("task_set", "october") != task_set:
        raise ValueError("SNAPSHOT OR TASK SET MISMATCH")
    if record["period"] != "test":
        raise ValueError("TEST PERIOD REQUIRED")
    legacy = "task_set" not in record
    if (type(record["seed"]) is not int or record["seed"] != 0 or record.get("origin_stride", 1 if legacy else None) != 1
            or record.get("trained", False if legacy else None) is not False
            or record.get("pooled", False if legacy else None) is not False):
        raise ValueError("REQUIRE SEED ZERO AND UNTRAINED FULL GRID")
    if record["settings"] != SETTINGS:
        raise ValueError("SETTINGS MISMATCH")
    kind = _recipe(record)
    if not legacy and "covariates" not in record:
        raise ValueError("MISSING COVARIATES FIELD")
    valid = record.get("validity_context_days", list(tasks.CONTEXT_DAYS) if legacy else None)
    if valid != list(tasks.validity_context_days(record["context_days"])):
        raise ValueError("INVALID VALIDITY WINDOWS")
    sensors = {s for s, task in roster.items() if kind is None or task.kind == kind}
    if task_set == "october" and "PARKPLATZ_EAZ" not in record["counts"]:
        sensors.discard("PARKPLATZ_EAZ")
    if set(record["counts"]) != sensors or set(record["tasks"]) != sensors or not sensors:
        raise ValueError("TASK ROSTER MISMATCH")
    for sensor in sensors:
        expected = json.loads(json.dumps(asdict(roster[sensor])))
        saved = record["tasks"][sensor]
        if legacy:
            for field in ("train_start", "season_start"):
                if field not in saved:
                    del expected[field]
        if saved != expected:
            raise ValueError(f"TASK MISMATCH FOR {sensor}")


# Rebuild validity including rejected candidates, long windows, exclusions and all coverage columns.
def _calendar(directory: Path, record: dict, roster: dict, series: dict) -> dict:
    saved = pd.read_csv(directory / "origins.csv", parse_dates=["origin"], float_precision="round_trip")
    calendars = {}
    days = tuple(record["context_days"])
    for sensor, counts in record["counts"].items():
        table = tasks.origin_table(series[sensor], roster[sensor], "test", days)
        calendars[sensor] = table
        n = int(table.valid.sum())
        if (counts["valid"] != n or counts.get("evaluated", n if "task_set" not in record else None) != n or
                counts["candidates"] != len(table) or counts["reasons"] != table.reason.value_counts().to_dict() or
                set(counts["contexts"]) != {f"{d}d" for d in days}):
            raise ValueError(f"COUNTS MISMATCH FOR {sensor}")
        for label, totals in counts["contexts"].items():
            if not n and any(totals[key] != 0 for key in ("ok", "fallback", "failed", "crossed_steps")):
                raise ValueError(f"NONEMPTY COUNTS FOR {sensor} {label}")
    expected = pd.concat([frame.assign(sensor=s) for s, frame in calendars.items()], ignore_index=True)
    keys = ["sensor", "origin"]
    if not saved.set_index(keys).sort_index().equals(expected.set_index(keys).sort_index()):
        raise ValueError("ORIGIN CALENDAR MISMATCH")
    return {s: pd.DatetimeIndex(t.loc[t.valid, "origin"]) for s, t in calendars.items()}


# A unique complete Cartesian grid also ensures that no invalid origin or extra sensor can enter.
def _grid(frame: pd.DataFrame, valid: dict, days: list[int], column: str, steps: tuple, label: str) -> None:
    expected = pd.MultiIndex.from_tuples([(s, f"{d}d", o) for s, origins in valid.items()
                                         for d in days for o in origins], names=["sensor", "context", "origin"])
    frame.sort_values([*expected.names, column], inplace=True, ignore_index=True)
    if (len(frame) != len(expected) * len(steps) or
            not np.array_equal(frame[column], np.tile(steps, len(expected))) or
            not pd.MultiIndex.from_frame(frame[expected.names]).equals(expected.sort_values().repeat(len(steps)))):
        raise ValueError(f"INCOMPLETE OR DUPLICATE {label} GRID")


# Check the median identities that permit reuse of 28-day comparator runs at short histories.
def _comparator(model: str, history: pd.Series, origins: pd.DatetimeIndex, medians: np.ndarray) -> None:
    if model not in ("ag_naive", "ag_snaive96"):
        return
    positions = history.index.get_indexer(origins)
    offsets = -1 if model == "ag_naive" else np.arange(tasks.HORIZON) - tasks.SEASON
    expected = history.to_numpy()[positions[:, None] + offsets]
    if not np.allclose(medians, expected, rtol=1e-7, atol=1e-10):
        raise ValueError("COMPARATOR MEDIAN MISMATCH")


# Reproduce each score with the runner's metric implementation. Failed origins stay in the grid with missing values.
def _verify_cell(record: dict, sensor: str, label: str, origins: pd.DatetimeIndex, history: pd.Series,
                 targets: np.ndarray, scales: np.ndarray, metrics: pd.DataFrame, forecasts: pd.DataFrame) -> None:
    h = tasks.HORIZON
    steps = tasks.REPORT_STEPS
    statuses = forecasts.status.to_numpy()[::h]
    if (not np.isin(statuses, ["ok", "fallback", "failed"]).all() or
            not np.array_equal(forecasts.status, statuses.repeat(h)) or
            not np.array_equal(metrics.status, statuses.repeat(len(steps)))):
        raise ValueError("INCONSISTENT STATUS")
    counts = record["counts"][sensor]["contexts"][label]
    if (any(counts[s] != (statuses == s).sum() for s in ("ok", "fallback", "failed")) or
            not 0 <= counts["crossed_steps"] <= len(forecasts)):
        raise ValueError("STATUS COUNTS MISMATCH")
    if not np.array_equal(forecasts.y, targets.ravel()):
        raise ValueError("TARGET MISMATCH")
    if not np.array_equal(metrics.scale, scales.repeat(len(steps)), equal_nan=True):
        raise ValueError("SCALE MISMATCH")
    if not metrics.context_steps.eq(int(label[:-1]) * BUCKETS_PER_DAY).all():
        raise ValueError("INVALID CONTEXT LENGTH")
    q = forecasts[QUANTILES].to_numpy(dtype=float).reshape(len(origins), h, len(QUANTILES))
    ok = statuses != "failed"
    if (not np.isnan(q[~ok]).all() or not np.isfinite(q[ok]).all() or (np.diff(q[ok], axis=2) < 0).any() or
            (record["model_params"]["point_only"] and (np.diff(q[ok], axis=2) != 0).any())):
        raise ValueError("INVALID QUANTILES")
    _comparator(record["model"], history, origins[ok], q[ok, :, tasks.QUANTILE_LEVELS.index(0.5)])
    expected = np.full((len(origins), len(steps), len(METRICS)), np.nan)
    for i in np.flatnonzero(ok):
        rows = window_metrics(targets[i], q[i], tasks.QUANTILE_LEVELS, scales[i], steps)
        expected[i] = [[row[k] for k in METRICS] for row in rows]
    if not np.allclose(metrics[list(METRICS)], expected.reshape(-1, len(METRICS)), equal_nan=True,
                       rtol=1e-12, atol=1e-12):
        raise ValueError("RECOMPUTED SCORES DIFFER")


# Verify past and known input columns, coverage and the historical profile frozen at the period boundary.
def _verify_covariates(record: dict, roster: dict, raw: dict, series: dict, task_set: str) -> None:
    for sensor, counts in record["counts"].items():
        expected = None
        if record.get("covariates"):
            task = roster[sensor]
            start, end = tasks.period_bounds(task, "test")
            earliest = start - pd.Timedelta(days=max(record["validity_context_days"]))
            frame, kinds, info = covariates.build(record["covariates"]["set"], sensor, raw, series[sensor], task,
                                                  start, (earliest, end), tasks.set_stations(task_set))
            expected = {"columns": kinds, "coverage": covariates.coverage(frame, kinds, earliest, end), **info}
        if counts.get("covariates") != expected:
            raise ValueError(f"INPUT COLUMNS, COVERAGE OR PROFILE MISMATCH FOR {sensor}")


# The runner builds metrics from a list of rows, so an all-excluded run has no metrics header.
# Its forecast file still has the full header. Accept exactly this pair and restore the types pandas cannot infer.
def _empty_tables(directory: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    with (directory / "metrics.csv").open("rb") as stream:
        if stream.read(3) not in (b"\n", b"\r\n"):
            raise ValueError("INVALID EMPTY METRICS FILE")
    keys = {"sensor": object, "context": object, "origin": "datetime64[ns]"}
    metrics = {**keys, "status": object, "context_steps": int, "scale": float, "horizon_steps": int,
               **dict.fromkeys(METRICS, float)}
    forecasts = {**keys, "step": int, "timestamp": "datetime64[ns]", "status": object, "y": float,
                 **dict.fromkeys(QUANTILES, float)}
    header = ",".join(forecasts).encode()
    with gzip.open(directory / "forecasts.csv.gz", "rb") as stream:
        if stream.read(len(header) + 3) not in (header + b"\n", header + b"\r\n"):
            raise ValueError("INVALID EMPTY FORECASTS FILE")
    return (pd.DataFrame({k: pd.Series(dtype=t) for k, t in metrics.items()}),
            pd.DataFrame({k: pd.Series(dtype=t) for k, t in forecasts.items()}))


# Validate one complete file pair at a time before dropping parking and unused deciles.
def _read(directory: Path, record: dict, roster: dict, series: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid = _calendar(directory, record, roster, series)
    if any(len(origins) for origins in valid.values()):
        try:
            metrics = pd.read_csv(directory / "metrics.csv", parse_dates=["origin"], float_precision="round_trip")
        except pd.errors.EmptyDataError as exc:
            raise ValueError("MISSING METRICS FOR VALID ORIGINS") from exc
        forecasts = pd.read_csv(directory / "forecasts.csv.gz", parse_dates=["origin", "timestamp"],
                                float_precision="round_trip")
    else:
        metrics, forecasts = _empty_tables(directory)
    days = record["context_days"]
    _grid(metrics, valid, days, "horizon_steps", tasks.REPORT_STEPS, "PREFIX")
    _grid(forecasts, valid, days, "step", tuple(range(1, tasks.HORIZON + 1)), "STEP")
    if not forecasts.timestamp.equals(forecasts.origin + (forecasts.step - 1) * tasks.STEP):
        raise ValueError("TIMESTAMP MISMATCH")
    by_metric = metrics.groupby(["sensor", "context"])
    by_forecast = forecasts.groupby(["sensor", "context"])
    for sensor, origins in valid.items():
        history = series[sensor]
        targets = np.array([tasks.target_window(history, o).to_numpy(dtype=float) for o in origins])
        scales = np.array([seasonal_scale(tasks.scale_history(history, o, roster[sensor]), tasks.SEASON)
                           for o in origins])
        if record["counts"][sensor]["undefined_scale"] != np.isnan(scales).sum():
            raise ValueError("UNDEFINED SCALE COUNT MISMATCH")
        if not len(origins):
            continue
        for day in days:
            key = (sensor, f"{day}d")
            _verify_cell(record, *key, origins, history, targets, scales,
                         by_metric.get_group(key), by_forecast.get_group(key))
    columns = ["sensor", "context", "origin", "step", "status", "y", "q0.1", "q0.5", "q0.9"]
    ids = {key: record[key] for key in ("run_id", "model", "seed")}
    return (metrics.loc[metrics.sensor != "PARKPLATZ_EAZ"].assign(**ids),
            forecasts.loc[forecasts.sensor != "PARKPLATZ_EAZ", columns].assign(**ids))


# Authenticate each source separately, including when both records appear to have identical settings.
def _check_moirai_lock(record: dict, task_set: str, hashes: dict) -> None:
    run_id = record["run_id"]
    if run_id not in (MOIRAI_LEGACY, MOIRAI_GRID):
        return
    data = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    if (task_set != "october" or record["model"] != "moirai2_small"
            or hashlib.sha256(data).hexdigest() != MOIRAI_LOCKS[run_id]):
        raise ValueError("MOIRAI SOURCE LOCK MISMATCH")
    params = record["model_params"]
    if (record["model_info"]["uni2ts"] != MOIRAI_VERSIONS["uni2ts"]
            or (run_id == MOIRAI_LEGACY and "no_deps_versions" in params)
            or (run_id == MOIRAI_GRID and params.get("no_deps_versions") != MOIRAI_VERSIONS)):
        raise ValueError("INVALID MOIRAI DEPENDENCY RECORD")


# Compare copies only. Never attribute the later environment's versions to the earlier run.
def _check_settings(merged: dict, spec: dict, run_id: str) -> bool:
    ids = {*merged["sources"], run_id}
    exception = len(ids) > 1 and not ids.isdisjoint(MOIRAI_LOCKS)
    if exception:
        if ids != {MOIRAI_LEGACY, MOIRAI_GRID}:
            raise ValueError("UNAPPROVED MOIRAI PARTNER")
        merged, spec = merged.copy(), spec.copy()
        modern = spec if run_id == MOIRAI_GRID else merged
        modern["model_params"] = {k: v for k, v in modern["model_params"].items() if k != "no_deps_versions"}
    if any(merged[k] != v for k, v in spec.items()):
        raise ValueError("INCOMPATIBLE MODEL SETTINGS")
    return exception


# The identity of a snapshot, only if it is the one its task set stands for.
def snapshot_identity(snapshot: Path, task_set: str) -> dict:
    manifest = json.loads((snapshot / MANIFEST_NAME).read_text())
    identity = {"id": manifest["snapshot_id"], "manifest_sha256": sha256_file(snapshot / MANIFEST_NAME)}
    prefix = "external" if task_set.startswith("external") else "sensbee"
    cutoff = pd.Timestamp(manifest["until"])
    expected = pd.Timestamp("2027-01-04" if task_set in tasks.LATER_SETS else tasks.CONFIRM_START)
    if identity["id"] != f"{prefix}-{cutoff.date()}" or cutoff != expected:
        raise ValueError("WRONG SNAPSHOT FOR TASK SET")
    return identity


# Merge by explicit provenance. The source ledger retains the original windows, environments and exclusions.
def load_inputs(run_dirs: list[Path], snapshot: Path, task_set: str,
                outages: Path | tasks.OutageFile | None = None) -> tuple[dict, pd.DataFrame, pd.DataFrame, dict]:
    if not run_dirs:
        raise ValueError("NO RUNS")
    identity = snapshot_identity(snapshot, task_set)
    if task_set in tasks.LATER_SETS:
        outages = tasks.read_outages(outages)
    raw = load_snapshot(snapshot)
    roster, _ = tasks.task_set(task_set, snapshot, outages, frames=raw)
    series = {s: tasks.target_series(raw[s], task) for s, task in roster.items()}
    records, sources, metrics, forecasts = {}, {}, [], []
    for directory in sorted(run_dirs):
        try:
            raw_record = (directory / "run.json").read_bytes()
            record = json.loads(raw_record)
            run_id, model = record["run_id"], record["model"]
            if run_id in sources:
                raise ValueError("DUPLICATE RUN ID")
            if run_id != directory.name:
                raise ValueError("RUN ID MISMATCH")
            _metadata(record, identity, task_set, roster)
            if outages is not None:
                outages.verify(record)
            hashes = {"run.json": hashlib.sha256(raw_record).hexdigest()}
            hashes.update({f: sha256_file(directory / f) for f in ("metrics.csv", "origins.csv", "forecasts.csv.gz")})
            if hashes["forecasts.csv.gz"] != record["forecasts_sha256"]:
                raise ValueError("FORECAST HASH MISMATCH")
            _check_moirai_lock(record, task_set, hashes)
            spec = {k: record.get(k) for k in ("model", "model_params", "covariates", "seed")}
            merged = records.setdefault(model, {**spec, "context_days": [], "sources": [], "empty_cells": {}})
            exception = _check_settings(merged, spec, run_id)
            if set(merged["context_days"]).intersection(record["context_days"]):
                raise ValueError("OVERLAPPING CONTEXTS")
            merged["context_days"] = sorted(merged["context_days"] + record["context_days"])
            merged["sources"].append(run_id)
            _verify_covariates(record, roster, raw, series, task_set)
            merged["empty_cells"].update({(s, f"{d}d"): run_id for s, c in record["counts"].items()
                                          if c["valid"] == 0 and not roster[s].secondary for d in record["context_days"]})
            m, f = _read(directory, record, roster, series)
            metrics.append(m)
            forecasts.append(f)
            sources[run_id] = {k: record[k] for k in ("model", "model_params", "model_info", "versions", "code",
                                                       "platform", "context_days", "seed", "snapshot", "period")}
            sources[run_id].update(hashes=hashes, covariates=record.get("covariates"), task_set=task_set,
                                   validity_context_days=list(tasks.validity_context_days(record["context_days"])),
                                   counts={s: {k: v for k, v in c.items() if k != "covariates"}
                                           for s, c in record["counts"].items()})
            if outages is not None:
                sources[run_id]["outages"] = record["outages"]
            if exception:
                sources[MOIRAI_LEGACY]["comparison_exception"] = {
                    "partner": MOIRAI_GRID, "missing": "model_params.no_deps_versions",
                    "unverified_versions": ["jaxtyping", "wadler_lindig"], "outside_declared_pins": True,
                    "evidence": "Original requirements-moirai.txt pins and matching validation smoke forecast hashes. "
                                "The original run recorded uni2ts only. Auxiliary versions were not imputed.",
                }
        except (KeyError, AttributeError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"INVALID RUN {directory.name}: {exc}") from exc
    logger.info("VERIFIED %d RUNS FOR %s", len(sources), task_set)
    return records, pd.concat(metrics, ignore_index=True), pd.concat(forecasts, ignore_index=True), sources
