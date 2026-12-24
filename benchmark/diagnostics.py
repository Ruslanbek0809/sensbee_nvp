# Diagnostics for the context-length ablation, built only from harness run files.
# They answer two questions:
# - does a forecast keep the daily cycle (amplitude and shape of its median compared with the reference's median)?
# - how does the error depend on the hour of the origin?
#
# The reference (Seasonal Naive m = 96, D-B6) repeats the last observed day, so its median is the daily cycle the
# context ends with.
# - amplitude_ratio = std of the model's median over the horizon / std of the reference's median.
#   About 0 means a flat forecast, about 1 means the cycle's full swing.
# - shape_correlation = the correlation of the two medians. About 1 means the same daily shape.
# reference_last_day_difference() checks the "last observed day" property on the snapshot.
#
# stream_silences() lists when an event sensor was silent although the hall is usually open: candidates for the outage
# file (tasks.load_outages). The fill rule turns such a silence into zeros, so an unlisted outage looks like a closure.

import numpy as np
import pandas as pd

from benchmark.covariates import open_share, series_open_profile
from benchmark.tasks import (
    BUCKETS_PER_DAY, HALL_CONTEXT_DAYS, STEP, SensorTask, bucket_15min, target_series,
)

KEYS = ["model", "sensor", "context", "origin"]
MIN_SILENT_OPEN = 24  # usually open 15-min slots (6 h): longer than the halls' ordinary early closings


# Medians of complete forecast windows as a matrix: one row per (model, sensor, context, origin), one column per step.
# Failed origins are dropped. Returns (keys of the rows, medians).
def _median_windows(forecasts: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    ok = forecasts[forecasts["status"] != "failed"].sort_values(KEYS + ["step"])
    steps = int(ok["step"].max())
    medians = ok["q0.5"].to_numpy(dtype=float).reshape(-1, steps)
    keys = ok[KEYS].iloc[::steps].reset_index(drop=True)
    return keys, medians


# Amplitude ratio and shape correlation of every model forecast against the reference's forecast for the same sensor
# and origin.
# - forecasts: rows of forecasts.csv.gz with a "model" column.
# - reference: the reference run's rows at its context (no "model" column needed).
# Both values are NaN when the reference median is constant. The correlation is also NaN when the model's median is.
def shape_table(forecasts: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    keys, medians = _median_windows(forecasts)
    ref_keys, ref_medians = _median_windows(reference.assign(model="reference"))
    ref_index = {(s, o): i for i, (s, o) in enumerate(zip(ref_keys["sensor"], ref_keys["origin"]))}
    rows = [ref_index[(s, o)] for s, o in zip(keys["sensor"], keys["origin"])]
    ref = ref_medians[rows]
    model_std, ref_std = medians.std(axis=1), ref.std(axis=1)
    centred = (medians - medians.mean(axis=1, keepdims=True)) * (ref - ref.mean(axis=1, keepdims=True))
    with np.errstate(divide="ignore", invalid="ignore"):
        amplitude = np.where(ref_std > 0, model_std / ref_std, np.nan)
        correlation = np.where((ref_std > 0) & (model_std > 0), centred.mean(axis=1) / (model_std * ref_std), np.nan)
    return keys.assign(amplitude_ratio=amplitude, shape_correlation=correlation)


# Mean model error / mean reference error per model, sensor, context, horizon and UTC hour of the origin.
# Only origins where both have a finite value count.
# - metrics: metrics.csv rows with a "model" column.
# - reference: the reference run's rows at its context.
def hour_table(metrics: pd.DataFrame, reference: pd.DataFrame, metric: str = "MASE") -> pd.DataFrame:
    ref = reference[["sensor", "origin", "horizon_steps", metric]].rename(columns={metric: "reference_error"})
    paired = metrics[["model", "sensor", "context", "origin", "horizon_steps", metric]].merge(
        ref, on=["sensor", "origin", "horizon_steps"])
    paired = paired[np.isfinite(paired[metric]) & np.isfinite(paired["reference_error"])]
    paired = paired.assign(hour=pd.to_datetime(paired["origin"]).dt.hour)
    out = paired.groupby(["model", "sensor", "context", "horizon_steps", "hour"]).agg(
        n_origins=(metric, "size"), error=(metric, "mean"), reference_error=("reference_error", "mean")).reset_index()
    return out.assign(relative_error=out["error"] / out["reference_error"])


# Largest |reference median − the last day of the context| over all origins of the reference rows, per sensor.
# It is 0 when the reference forecast repeats the last observed day exactly.
# series: the target series of each sensor.
# The last day comes from the forward-filled series, as in tasks.context_window. Forward filling never looks ahead,
# so the series can be filled once per sensor instead of once per origin.
def reference_last_day_difference(reference: pd.DataFrame, series: dict[str, pd.Series]) -> dict[str, float]:
    keys, medians = _median_windows(reference.assign(model="reference"))
    out = {}
    for sensor, rows in keys.groupby("sensor").groups.items():
        filled = series[sensor].ffill().dropna()
        values = filled.to_numpy(dtype=float)
        ends = filled.index.searchsorted(pd.to_datetime(keys.loc[rows, "origin"]))  # first bucket at or after origin
        last_days = np.stack([values[end - BUCKETS_PER_DAY:end] for end in ends])
        out[sensor] = float(np.abs(medians[rows] - last_days).max())
    return out


# Silences of an event sensor in [start, end) that cover at least MIN_SILENT_OPEN usually open slots. A slot is usually open when at least half of the days in the HALL_CONTEXT_DAYS
# before the silence had visitors in that Berlin weekday and slot.
# Returns start, end, hours, open_slots and whether the exclusions cover the whole silence.
# It finds candidates only: a holiday closure looks the same, so each one needs independent evidence. An outage of less
# than 6 usually open hours is not found.
def stream_silences(raw: pd.DataFrame, task: SensorTask, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    seen = bucket_15min(raw, task.column, task.aggregation).dropna().index
    seen = seen[(seen >= start) & (seen < end)]
    series = target_series(raw, task)
    edges = [start - STEP, *seen, end]
    rows = []
    for before, after in zip(edges, edges[1:]):
        silent = pd.date_range(before + STEP, after, freq=STEP, inclusive="left")
        if len(silent) < MIN_SILENT_OPEN:
            continue
        history = series.loc[before + STEP - pd.Timedelta(days=HALL_CONTEXT_DAYS): before]
        usual = int((open_share(silent, series_open_profile(history)) >= 0.5).sum()) if len(history) else 0
        if usual >= MIN_SILENT_OPEN:
            covered = silent[0]
            for start_time, end_time in sorted((pd.Timestamp(a), pd.Timestamp(b)) for a, b, _ in task.exclusions):
                if start_time > covered:
                    break
                covered = max(covered, end_time)
            listed = covered >= after
            rows.append({"start": silent[0], "end": after, "hours": len(silent) * (STEP / pd.Timedelta("1h")),
                         "open_slots": usual, "listed": listed})
    return pd.DataFrame(rows, columns=["start", "end", "hours", "open_slots", "listed"])
