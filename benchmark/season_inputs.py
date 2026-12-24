# Reconstruct the planned populations before reading scores. Stream one sensor and length at a time.
import csv
import dataclasses
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark import onboarding_inputs as replay, report, tasks as t
from benchmark.metrics import METRICS, seasonal_scale
from benchmark.models.autogluon_models import MAX_WORKERS
from benchmark.snapshot import MANIFEST_NAME, git_state, load_snapshot, sha256_file

logger = logging.getLogger(__name__)
FILES = ("run.json", "origins.csv", "metrics.csv", "forecasts.csv.gz")
VERSIONS = dict(python="3.13.3", numpy="2.3.5", pandas="2.3.3")
PACKAGES = {
    'accelerate': '1.15.0',
    'autogluon.timeseries': '1.6.3',
    'chronos-forecasting': '2.3.2',
    'coreforecast': '0.0.16',
    'gluonts': '0.17.0',
    'huggingface_hub': '1.33.0',
    'joblib': '1.6.0',
    'lightgbm': '4.7.0',
    'lightning': '2.6.6',
    'mlforecast': '0.14.0',
    'peft': '0.19.1',
    'scipy': '1.18.1',
    'statsforecast': '2.0.1',
    'statsmodels': '0.15.0',
    'timesfm': '3.0.2',
    'tirex-ts': '1.4.2',
    'torch': '2.10.0',
    'transformers': '5.14.1',
    'uni2ts': None,
}


# Canonical JSON also distinguishes false from zero and 1 from 1.0.
def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


# Bind every ordered origin, including rejection reasons and context shares.
def fingerprint(table: pd.DataFrame) -> str:
    return hashlib.sha256(table.to_csv(index=False).encode()).hexdigest()


# Resolve both networks before reading any run. The same eligibility applies to all prefixes.
def population(snapshot: Path, peer: Path) -> tuple:
    networks, calendars, plan = {}, {}, {}
    for net, path in (("october", snapshot), ("external", peer)):
        if t.season_network(path) != net:
            raise ValueError("WRONG SEASONAL SNAPSHOT ORDER")
        roster = t.seasonal_tasks(net)
        raw = load_snapshot(path)
        series = {s: t.target_series(raw[s], task) for s, task in roster.items()}
        networks[net] = path, roster, raw, series
        for s, task in roster.items():
            for grid in (False, True):
                calendars[s, grid] = t.origin_table(series[s], task, "test", t.SEASON_GRID if grid else (28,))
        for model, (sensors, days) in t.season_jobs(roster).items():
            for s in sensors:
                table = calendars[s, days == t.SEASON_GRID]
                for d in days:
                    plan[s, model, d] = pd.DatetimeIndex(table.loc[table.valid, "origin"])
    return networks, calendars, plan


# Complete registry settings for the locked CPU environment. Never construct a model during replay.
def parameters(model: str) -> dict:
    name = model.split("+")[0]
    if name == "sf_mstl_arima":
        return dict(library="statsforecast", model="MSTL", season_length=[96],
                    trend_forecaster="AutoARIMA(season_length=1)", n_jobs=MAX_WORKERS, point_only=False)
    if name in replay.COMPARATORS:
        method, period = replay.COMPARATORS[name]
        hp = dict(max_ts_length=None, use_fallback_model=False, n_jobs=MAX_WORKERS)
        if period:
            hp["seasonal_period"] = period
        return dict(library="autogluon.timeseries", model=method, hyperparameters=hp, point_only=name == "ag_savg672")
    if name == t.RECENT:
        return dict(base=parameters("chronos2"), rule="every quantile = 0 where open_share < threshold",
                    threshold=0.3, profile=replay.RECENT_PROFILE, point_only=False, base_model="chronos2")
    model_id, revision = replay.ZERO_SHOT[name].weights[:2]
    extra = {
        "chronos_bolt_base": dict(beyond_native_horizon="library quantile-expansion heuristic"),
        "tirex": dict(licence="NXAI Community Licence"),
        "moirai2_small": dict(licence="CC-BY-NC-4.0",
                              outside_declared_pins="uni2ts 2.0.0 with torch 2.10, numpy 2.3 (--no-deps)",
                              no_deps_versions=dict(uni2ts="2.0.0", jaxtyping="0.2.38", wadler_lindig="0.1.7")),
    }
    return dict(model_id=model_id, revision=revision, device="cpu", dtype="float32", point_only=False,
                batch_size=256 if name == "chronos2" else 64, torch_threads=1 if name == "tirex" else 5,
                **replay.MODEL_SETTINGS[name], **extra.get(name, {}))


# Match the run against the checked-out release. Do not infer legacy fields.
def validate(record: dict, network: tuple, net: str, commit: str) -> None:
    path, roster, raw, series = network
    model = record["model"]
    jobs = t.season_jobs(roster)
    if model not in jobs:
        raise ValueError("UNAUTHORIZED SEASONAL RECIPE")
    sensors, days = jobs[model]
    manifest = path / MANIFEST_NAME
    expected = dict(task_set="seasons", period="test", origin_stride=1, seed=0, trained=False, pooled=False,
                    snapshot=dict(id=json.loads(manifest.read_text())["snapshot_id"], manifest_sha256=sha256_file(manifest)),
                    code=dict(repo="sensbee_nvp", commit=commit, dirty=False), settings=replay.SETTINGS,
                    tasks={s: dataclasses.asdict(roster[s]) for s in sensors},
                    versions=VERSIONS,
                    model_info={**PACKAGES, "uni2ts": "2.0.0" if model == "moirai2_small" else None},
                    model_params=parameters(model), context_days=days, validity_context_days=t.validity_context_days(days))
    for k, value in expected.items():
        if canonical(record[k]) != canonical(value):
            raise ValueError(f"SEASONAL IDENTITY MISMATCH {k}")
    start, end = [datetime.strptime(record[k], "%Y-%m-%dT%H:%M:%S") for k in ("started_utc", "finished_utc")]
    runtime = record["runtime_s"]
    if (not commit or record["run_id"] != f"{start:%Y-%m-%dT%H%M%SZ}_{model}" or end < start
            or not np.isfinite(runtime) or runtime < 0 or abs((end-start).total_seconds()-runtime) > 1.001
            or set(record["counts"]) != set(sensors)):
        raise ValueError("INVALID RUN ID, TIME OR SENSOR ROSTER")
    if model != "sf_mstl_arima":
        replay._recipe(record)
    if bool(record["covariates"]) != ("+" in model) or ("+" not in model and record["covariates"] is not None):
        raise ValueError("INVALID SEASONAL COVARIATES")
    replay._verify_covariates(record, roster, raw, series, net)


# Recompute the raw interval denominators and retain exact file row addresses (header is row 1).
def compact(metrics: pd.DataFrame, forecasts: pd.DataFrame, opened: np.ndarray, point: bool,
            crossings: list, metric_row: int, step_row: int, hall: bool = False) -> tuple:
    q = forecasts[replay.QUANTILES].to_numpy().reshape(-1, 96, 9)
    y = forecasts.y.to_numpy().reshape(-1, 96)
    valid = np.isfinite(q[:, :, 4])
    eligible = opened & valid & (not point)
    hit = eligible & (q[:, :, 0] <= y) & (y <= q[:, :, 8])
    metrics = metrics.copy()
    metrics["metric_row"] = metric_row + np.arange(len(metrics))
    metrics["first_step_row"] = step_row + np.arange(len(metrics)) // 3 * 96
    for name, array in (("hits", hit), ("eligible_steps", eligible), ("open_steps", opened),
                        ("negative_low", q[:, :, 0] < 0), ("negative_median", q[:, :, 4] < 0),
                        ("negative_deciles", (q < 0).sum(axis=2)), ("crossings", np.asarray(crossings))):
        metrics[name] = array.cumsum(axis=1)[:, [3, 23, 95]].ravel()
    if point:
        metrics[["QL", "SQL"]] = np.nan
    metrics["COV80"] = metrics.hits / metrics.eligible_steps.replace(0, np.nan)
    if hall:
        clipped = np.maximum(0., q)
        scores = [row for i, scale in enumerate(metrics.scale.to_numpy()[::3])
                  for row in replay.window_metrics(y[i], clipped[i], t.QUANTILE_LEVELS, scale, t.REPORT_STEPS)]
        for col in METRICS[:-1]:
            metrics["clipped_"+col] = [row[col] for row in scores] if not point or col not in ("QL", "SQL") else np.nan
        covered = eligible & (clipped[:, :, 0] <= y) & (y <= clipped[:, :, 8])
        hits = covered.cumsum(axis=1)[:, [3, 23, 95]].ravel()
        metrics["clipped_COV80"] = hits / metrics.eligible_steps.replace(0, np.nan)
    return metrics.set_index(["origin", "horizon_steps"]), abs(y-q[:, :, 4])


# The original CSV order is part of the address contract. Never sort away a shifted source row.
def read_cells(folder: Path, record: dict, network: tuple, valid: dict, masks: dict) -> dict:
    path, roster, _, series = network
    cells = {}
    model = record["model"]
    mr = fr = 2
    # Runner fields are unquoted. Neither empty lines nor embedded quoted newlines
    # may disappear during parsing and shift the subsequent physical addresses.
    options = dict(iterator=True, float_precision="round_trip", skip_blank_lines=False, quoting=csv.QUOTE_NONE)
    with (pd.read_csv(folder / FILES[2], parse_dates=["origin"], **options) as ms,
          pd.read_csv(folder / FILES[3], parse_dates=["origin", "timestamp"], **options) as fs):
        for s in t.season_jobs(roster)[model][0]:
            origins = valid[s]
            n = len(origins)
            x, task = series[s], roster[s]
            mask_key = s, tuple(origins)
            if mask_key not in masks:
                opened = np.ones((n, 96), dtype=bool)
                if task.kind == "visitors":
                    pairs = pd.DataFrame(dict(sensor=s, origin=origins))
                    opened = report.open_slots(path, roster, pairs).open.to_numpy().reshape(n, 96)
                masks[mask_key] = opened
            opened = masks[mask_key]
            targets = np.array([t.target_window(x, o).to_numpy() for o in origins])
            scales = np.array([seasonal_scale(t.scale_history(x, o, task), 96) for o in origins])
            if record["counts"][s]["undefined_scale"] != np.isnan(scales).sum():
                raise ValueError("INVALID SCALE COUNT")
            for d in record["context_days"]:
                label = f"{d}d"
                try:
                    m, f = ms.get_chunk(n*3), fs.get_chunk(n*96)
                except StopIteration as exc:
                    raise ValueError("MISSING SOURCE ROWS") from exc
                if (set(f) != {"sensor", "origin", "context", "timestamp", "status", "step", "y", *replay.QUANTILES}
                        or set(m) != {"sensor", "origin", "context", "status", "context_steps", "scale",
                                      "horizon_steps", *METRICS}):
                    raise ValueError("INVALID SOURCE COLUMNS")
                for frame, col, steps in ((m, "horizon_steps", t.REPORT_STEPS), (f, "step", range(1, 97))):
                    if (not frame.sensor.eq(s).all() or not frame.context.eq(label).all()
                            or not np.array_equal(frame.origin, origins.repeat(len(steps)))
                            or not np.array_equal(frame[col], np.tile(steps, n))):
                        raise ValueError("INVALID SOURCE GRID")
                if not f.timestamp.equals(f.origin + (f.step-1)*t.STEP):
                    raise ValueError("INVALID STEP TIMESTAMP")
                replay._verify_cell(record, s, label, origins, x, targets, scales, m, f)
                counts = record["counts"][s]["contexts"][label]
                crossed = np.zeros(n*96, dtype=bool)
                indices = counts["crossed_indices"]
                if any(type(i) is not int or not 0 <= i < len(f) for i in indices):
                    raise ValueError("INVALID CROSSING INDEX")
                crossed[indices] = True
                if (crossed.sum() != counts["crossed_steps"] or len(indices) != crossed.sum()
                        or (crossed & f.status.eq("failed")).any()):
                    raise ValueError("CROSSING COUNT MISMATCH")
                if model == t.RECENT:
                    closed = ~opened.ravel() & f.status.ne("failed").to_numpy()
                    if (f.loc[closed, replay.QUANTILES] != 0).any().any():
                        raise ValueError("INVALID RECENT MASK")
                m["run_id"] = folder.name
                m["effective_steps"] = min(2048, d*96) if model in ("tirex", "chronos_bolt_base") else d*96
                cells[s, model, d] = compact(m, f, opened, model == "ag_savg672", crossed.reshape(n, 96), mr, fr,
                                                    hall=task.kind == "visitors")
                mr += len(m)
                fr += len(f)
        for reader in (ms, fs):
            try:
                if len(reader.read(1)):
                    raise ValueError("EXTRA SOURCE ROWS")
            except StopIteration:
                pass
    return cells


# Refuse ambiguous JSON keys even if both copies have the same value.
def unique(items: list) -> dict:
    if len(dict(items)) != len(items):
        raise ValueError("DUPLICATE MANIFEST KEY")
    return dict(items)


# Validate all input identities before evaluating any score. An absent whole job remains absent.
def load_runs(paths: list[Path], networks: dict) -> tuple:
    jobs, evidence, masks, cells = {}, {}, {}, {}
    commit = git_state()["commit"]
    for folder in sorted(paths):
        if folder.is_symlink() or any((folder/f).is_symlink() or not (folder/f).is_file() for f in FILES):
            raise ValueError("INVALID SOURCE FILE")
        hashes = {f: sha256_file(folder/f) for f in FILES}
        r = json.loads((folder/FILES[0]).read_text(), object_pairs_hook=unique)
        canonical(r)
        net = t.SEASON_NETWORKS.get(r["snapshot"]["manifest_sha256"])
        key = net, r["model"]
        if (net not in networks or key in jobs or folder.name != r["run_id"] or folder.name in evidence
                or r["forecasts_sha256"] != hashes[FILES[3]] or r["metrics_sha256"] != hashes[FILES[2]]
                or r["origins_sha256"] != hashes[FILES[1]]):
            raise ValueError("DUPLICATE JOB OR INVALID SOURCE HASH")
        validate(r, networks[net], net, commit)
        _, roster, _, series = networks[net]
        jobs[key] = folder, r, replay._calendar(folder, r, roster, series)
        evidence[folder.name] = dict(files=hashes, path=str(folder.resolve()), record=r)
    for (net, _), (folder, r, valid) in sorted(jobs.items()):
        cells.update(read_cells(folder, r, networks[net], valid, masks))
        if {f: sha256_file(folder/f) for f in FILES} != evidence[folder.name]["files"]:
            raise ValueError("SOURCE CHANGED DURING REPLAY")
    return cells, evidence
