# Benchmark tasks on a frozen snapshot. This module holds:
# - the 15-min target series of each sensor and its validation and test periods;
# - forecast origins every 6 h, with a validity rule (gaps, outages);
# - the context and target windows.
#
# Targets are built the way the service builds them (src/data_access/sensbee_client.py:145-161).
# - Every target starts as SensBee's AVG/MAX bucket.
# - Visitor counts are forward-filled for up to 2 h, set to 0 after that, and clipped at 0.
# - The parking counter is forward-filled.
# - Weather targets are never filled. An origin whose window has a gap is invalid, and only contexts are forward-filled.
# Every fill runs forward in time, and contexts are cut at the origin before filling.
# So no value at or after an origin can reach its context. Timestamps are naive UTC.
#
# Task sets (6a.11): "october" is TASKS, the tasks of snapshot sensbee-2026-10-01. "january" is built from the
# January 2027 snapshot (task_set): the confirmatory period of the frozen protocol, with its hall rules (P1; plan
# docs/plans/2026-11-14-phase-6a-11-task-sets-january-rules.md, decisions D1-D10):
# - An open day is a UTC date with at least OPEN_DAY_BUCKETS nonzero buckets.
# - A hall reopens on the first open day after 1 June that starts SPAN_DAYS days, all inside the data, with at least
#   SPAN_OPEN_DAYS open days. Its season ends on the last open day before the next 1 June that ends such a span.
# - The hall window runs from HALL_CONTEXT_DAYS after the reopening (not before CONFIRM_START) to the snapshot cutoff.
#   A window shorter than MIN_WINDOW_DAYS is not scored.
# - Fitted hall models train up to the window start (the period start, as for every task), from the first reopening
#   in the data, with each closed season (season end + 1 day to the next reopening) as an exclusion. The season
#   opening profile starts at the current reopening (season_start).
# "external" (6a.12 X3) is EXTERNAL_TASKS: three DWD stations near Ilmenau on the SensBee weather windows, from an
# external-<until> snapshot (scripts/snapshot_external.py). "external_january" is the same three stations on the
# confirmatory period.
#
# Outages of the confirmatory period (load_outages) come from a dated JSON file, because they can only be listed after
# the snapshot exists, when this code is frozen. The file's SHA-256 is recorded with every run.

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from benchmark.snapshot import BUCKET_FREQ, BUCKETS_PER_DAY, MANIFEST_NAME, bucket_15min, load_snapshot
from src.data_access.data_loader import CLOSURE_GAP_MINUTES, fill_event_series

STEP = pd.Timedelta(BUCKET_FREQ)
BUCKET_MINUTES = int(STEP / pd.Timedelta("1min"))
HORIZON = BUCKETS_PER_DAY                  # 96 steps = 24 h
REPORT_STEPS = (4, 24, 96)                 # metrics on the first 1 h, 6 h and 24 h of each forecast
CONTEXT_DAYS = (1, 7, 14, 28)
QUANTILE_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
ORIGIN_FREQ = "6h"                         # origins at 00/06/12/18 UTC
GUARD = HORIZON * STEP                     # ± around an origin: complete for weather, free of exclusions for all
MIN_CONTEXT_COVERAGE = 0.9                 # weather: observed share required in every context window
SEASON = BUCKETS_PER_DAY                   # daily season of the MASE/SQL scale and of seasonal naive
SCALE_DAYS = 28                            # history before an origin that the MASE/SQL scale is computed on
VALIDATION_DAYS = 28
CLOSURE_GAP_BUCKETS = CLOSURE_GAP_MINUTES // BUCKET_MINUTES  # visitors: ffill up to 120 min, then 0 (recorded in run.json)
TRAIN_GAP_BUCKETS = BUCKETS_PER_DAY        # training data: gaps longer than 24 h split it, shorter ones are filled
MIN_TRAIN_DAYS = 14                        # training pieces shorter than this are dropped
CONFIRM_START = "2026-10-01"               # January set: start of the confirmatory period (frozen protocol)
OPEN_DAY_BUCKETS = 16                      # January hall rules (P1, header): an open day's nonzero buckets
SPAN_DAYS = 7
SPAN_OPEN_DAYS = 5
HALL_CONTEXT_DAYS = 28                     # the hall window starts this many days after the reopening
MIN_WINDOW_DAYS = 14                       # a shorter hall window is reported as "too short"
CLOSED_SEASON = "closed season (P1)"       # reason of a closed season in a task's exclusions


# One sensor's forecasting task.
# - kind "regular": weather, gaps stay NaN.
# - kind "visitors": an event counter that resets overnight, filled with the service rule.
# - kind "counter": a drifting entry/exit counter, forward-filled.
# Periods are naive UTC. Validation is the VALIDATION_DAYS before test_start.
# exclusions: (start, end, reason), as [start, end) in naive UTC.
# train_start: where a fitted model's training data begins (None = the start of the series).
# season_start: where a hall's season opening profile begins (None = train_start; set by the January rules).
@dataclass(frozen=True)
class SensorTask:
    column: str
    aggregation: str
    kind: str
    test_start: str
    test_end: str
    exclusions: tuple[tuple[str, str, str], ...] = ()
    secondary: bool = False
    train_start: Optional[str] = None
    season_start: Optional[str] = None


# Periods where event sensors were silent because of an outage, not because nothing happened.
# Found by listing the silences > 2 h that start during opening hours (Oct 2025–May 2026).
# Every other one was a regular pause or an early closing.
STREAM_OUTAGE = ("2026-04-13 08:30", "2026-04-14 15:00",
                 "visitor stream and parking silent ~30 h from Mon 10:41 local; the weather stations kept reporting")
PARKING_SILENCE = ("2026-04-02 09:45", "2026-04-04 08:45",
                   "parking silent 46.8 h from Maundy Thursday 11:53 local while the visitor stream was alive "
                   "(holiday or parking-only outage; excluded to be safe)")

# Test = 56 days, the last 8 weeks of:
# - the snapshot, for weather;
# - the season, for the halls (last open day: Eishalle 28 Mar, Schwimmhalle 13 May 2026);
# - the time before the parking sensor stopped (17 Apr 2026), for parking.
# Parking is secondary: it is a drifting entry/exit counter, reported on its own and left out of the cross-sensor
# aggregate.
# The halls' training data starts at the first open day of the 2025/26 season. That is 2025-10-10, the first nonzero
# bucket of the shared visitor stream (before it there are only zeros and two stray test days).
# So a fitted model doesn't learn the closed summer.
TASKS: dict[str, SensorTask] = {
    "MANEBACH_WEATHER_STATION": SensorTask("temperature", "AVG", "regular", "2026-08-06", "2026-10-01"),
    "STUTZERBACH_WEATHER_STATION": SensorTask("temperature", "AVG", "regular", "2026-08-06", "2026-10-01"),
    "FRAUENWALD_WEATHER_STATION": SensorTask("temperature", "AVG", "regular", "2026-08-06", "2026-10-01"),
    "EISHALLE": SensorTask("visitors_total", "MAX", "visitors", "2026-02-01", "2026-03-29", (STREAM_OUTAGE,),
                           train_start="2025-10-10"),
    "SCHWIMMHALLE": SensorTask("visitors_total", "MAX", "visitors", "2026-03-19", "2026-05-14", (STREAM_OUTAGE,),
                               train_start="2025-10-10"),
    "PARKPLATZ_EAZ": SensorTask("Fahrzeuge_auf_Parkplatz", "AVG", "counter", "2026-02-20", "2026-04-17",
                                (STREAM_OUTAGE, PARKING_SILENCE), secondary=True),
}


# Returns [start, end) of a task's "test" or "validation" period.
def period_bounds(task: SensorTask, period: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    test_start = pd.Timestamp(task.test_start)
    if period == "test":
        return test_start, pd.Timestamp(task.test_end)
    if period == "validation":
        return test_start - pd.Timedelta(days=VALIDATION_DAYS), test_start
    raise ValueError(f"UNKNOWN PERIOD {period}")


# Builds a sensor's 15-min target on the complete UTC grid from its raw snapshot rows.
# It takes SensBee's bucket, then applies the fill rule of the sensor's kind. Weather keeps its gaps as NaN.
def target_series(raw: pd.DataFrame, task: SensorTask) -> pd.Series:
    buckets = bucket_15min(raw, task.column, task.aggregation)
    series = buckets.reindex(pd.date_range(buckets.index[0], buckets.index[-1], freq=BUCKET_FREQ))
    if task.kind == "visitors":
        series = fill_event_series(series, BUCKET_MINUTES)
    elif task.kind == "counter":
        series = series.ffill()
    return series


# Candidate origins of a period: every ORIGIN_FREQ from its start while the 24-h target window still ends inside it.
def candidate_origins(task: SensorTask, period: str) -> pd.DatetimeIndex:
    start, end = period_bounds(task, period)
    return pd.date_range(start, end - GUARD, freq=ORIGIN_FREQ)


# Share of observed buckets in [start, end). It uses the cumulative count of observed buckets on the series grid
# that starts at `first`. Buckets outside the series count as missing.
def _observed_share(cumulative: np.ndarray, first: pd.Timestamp, start: pd.Timestamp, end: pd.Timestamp) -> float:
    n = len(cumulative) - 1
    a = min(max((start - first) // STEP, 0), n)
    b = min(max((end - first) // STEP, 0), n)
    return float(cumulative[b] - cumulative[a]) / ((end - start) // STEP)


# Context lengths (days) the origin validity rule covers: CONTEXT_DAYS plus the given lengths.
# "All history" (None) has no fixed window to check, so it is left out.
def validity_context_days(context_days: tuple[Optional[int], ...] = ()) -> tuple[int, ...]:
    return tuple(sorted(set(CONTEXT_DAYS) | {days for days in context_days if days is not None}))


# Applies the validity rule to every candidate origin of a period. An origin is valid when:
# - no listed exclusion overlaps [origin - 24 h, origin + 24 h);
# - the longest context lies inside the series;
# - both 24-h windows around the origin are complete;
# - every context window is at least MIN_CONTEXT_COVERAGE observed.
# The context windows are CONTEXT_DAYS plus the given context_days, so a run with longer contexts has its long windows
# checked as well.
# Filled kinds (visitors, counter) have no gaps, so only the exclusions and the series bounds apply to them.
# Returns one row per candidate: the first failing reason, the observed share of each context window,
# and whether an exclusion lies inside the longest context (for a sensitivity check).
def origin_table(series: pd.Series, task: SensorTask, period: str,
                 context_days: tuple[Optional[int], ...] = ()) -> pd.DataFrame:
    context_days = validity_context_days(context_days)
    cumulative = np.concatenate([[0], np.cumsum(series.notna().to_numpy())])
    first = series.index[0]
    exclusions = [(pd.Timestamp(start), pd.Timestamp(end)) for start, end, _ in task.exclusions]
    longest = pd.Timedelta(days=max(context_days))
    rows = []
    for origin in candidate_origins(task, period):
        coverage = {days: _observed_share(cumulative, first, origin - pd.Timedelta(days=days), origin)
                    for days in context_days}
        if any(start < origin + GUARD and end > origin - GUARD for start, end in exclusions):
            reason = "excluded"
        elif origin - longest < first:
            reason = "short_history"
        elif _observed_share(cumulative, first, origin, origin + GUARD) < 1:
            reason = "target_gap"
        elif _observed_share(cumulative, first, origin - GUARD, origin) < 1:
            reason = "recent_gap"
        elif min(coverage.values()) < MIN_CONTEXT_COVERAGE:
            reason = "low_coverage"
        else:
            reason = "ok"
        rows.append({
            "origin": origin,
            "valid": reason == "ok",
            "reason": reason,
            **{f"coverage_{days}d": round(share, 4) for days, share in coverage.items()},
            "exclusion_in_context": any(start < origin and end > origin - longest for start, end in exclusions),
        })
    return pd.DataFrame(rows)


# The context of one origin: the last `steps` buckets of the series strictly before the origin, forward-filled
# (everything when steps is None). The series is cut at the origin before filling, so nothing at or after it can enter.
# A simulated new station keeps the entire grid for its neighbours. Only the visible suffix can supply fill values.
def context_window(series: pd.Series, origin: pd.Timestamp, steps: Optional[int], *,
                   target_days: Optional[int] = None) -> pd.Series:
    if target_days is not None:
        visible = target_days * BUCKETS_PER_DAY
        if steps is None or not 0 < visible < steps:
            raise ValueError("SHORT TARGET NEEDS A LONGER FIXED CONTEXT")
        grid = pd.date_range(end=origin - STEP, periods=steps, freq=BUCKET_FREQ)
        return series.reindex(grid[-visible:]).ffill().reindex(grid)
    past = series.loc[: origin - STEP].ffill().dropna()
    return past if steps is None else past.iloc[-steps:]


# The HORIZON target values from the origin on, NaN where the series has none.
def target_window(series: pd.Series | pd.DataFrame, origin: pd.Timestamp) -> pd.Series | pd.DataFrame:
    return series.reindex(pd.date_range(origin, periods=HORIZON, freq=BUCKET_FREQ))


# The values the MASE/SQL scale of an origin is computed on: the SCALE_DAYS before it (unfilled for weather).
# The task's exclusions are set to NaN, so an outage can't distort the scale.
def scale_history(series: pd.Series, origin: pd.Timestamp, task: SensorTask) -> np.ndarray:
    history = series.reindex(pd.date_range(origin - pd.Timedelta(days=SCALE_DAYS), origin, freq=BUCKET_FREQ,
                                           inclusive="left"))
    history[_excluded(history.index, task)] = np.nan
    return history.to_numpy(dtype=float)


# Marks the timestamps inside any of the task's exclusions ([start, end)).
def _excluded(index: pd.DatetimeIndex, task: SensorTask) -> np.ndarray:
    mask = np.zeros(len(index), dtype=bool)
    for start, end, _ in task.exclusions:
        mask |= (index >= pd.Timestamp(start)) & (index < pd.Timestamp(end))
    return mask


# Training data for a fitted model: the series strictly before the cutoff.
# When one model is fitted or tuned on several sensors, the cutoff is the earliest test start among them.
# The reason is that the periods of different sensors overlap
# (e.g. Schwimmhalle's validation lies inside Eishalle's test, and both share one event stream).
def training_series(series: pd.Series, cutoff: pd.Timestamp) -> pd.Series:
    return series.loc[: pd.Timestamp(cutoff) - STEP]


# The series a fitted model learns from: from task.train_start (when set) to strictly before the cutoff.
def training_history(series: pd.Series, task: SensorTask, cutoff: pd.Timestamp) -> pd.Series:
    history = training_series(series, cutoff)
    return history if task.train_start is None else history.loc[pd.Timestamp(task.train_start):]


# Training items for a fitted model: the series from task.train_start to strictly before the cutoff
# (training_history), cut into gap-free pieces.
# - Exclusions and gaps longer than TRAIN_GAP_BUCKETS split the series.
# - Shorter gaps are forward-filled (the context rule).
# - Pieces shorter than MIN_TRAIN_DAYS are dropped.
# So a model never learns long flat filled stretches or an outage. Every piece lies on the complete 15-min grid.
def training_items(series: pd.Series, task: SensorTask, cutoff: pd.Timestamp) -> list[pd.Series]:
    history = training_history(series, task, cutoff)
    missing = history.isna()
    run_length = missing.groupby((missing != missing.shift()).cumsum()).transform("size")
    split = (missing & (run_length > TRAIN_GAP_BUCKETS)) | _excluded(history.index, task)
    pieces = history[~split].groupby(split.cumsum()[~split])
    items = [piece.ffill().dropna() for _, piece in pieces]
    return [item for item in items if len(item) >= MIN_TRAIN_DAYS * BUCKETS_PER_DAY]


# The external set (6a.12 X3): DWD 10-minute air temperature (TT_10) of Martinroda (03204), Schmücke (04501) and
# Neuhaus am Rennweg (03513), on the same validation and test windows as the SensBee weather stations.
EXTERNAL_TASKS: dict[str, SensorTask] = {
    name: SensorTask("temperature", "AVG", "regular", "2026-08-06", "2026-10-01")
    for name in ("DWD_MARTINRODA", "DWD_SCHMUECKE", "DWD_NEUHAUS")
}

TASK_SETS = ("october", "january", "external", "external_january")
LATER_SETS = ("january", "external_january")  # the confirmatory period; these take an outage file


# The weather stations of a task set: its "regular" sensors, the neighbours of the "stations" covariate sets.
# Fixed per set, so a run on some of its sensors still gets all of them. "january" keeps the October stations.
def set_stations(name: str, snapshot: Optional[Path] = None) -> tuple[str, ...]:
    if name == "seasons":
        name = season_network(snapshot)
    if name not in TASK_SETS:
        raise ValueError(f"UNKNOWN TASK SET {name}")
    tasks = EXTERNAL_TASKS if name.startswith("external") else TASKS
    return tuple(sensor for sensor, task in tasks.items() if task.kind == "regular")


# Open days of a hall: True for each UTC date of the series with at least OPEN_DAY_BUCKETS buckets above 0.
def open_days(series: pd.Series) -> pd.Series:
    return (series > 0).groupby(series.index.normalize()).sum() >= OPEN_DAY_BUCKETS


# The first open day in [after, before) that starts SPAN_DAYS dates, all inside the data, with at least
# SPAN_OPEN_DAYS open days; None if there is none. `days` is open_days() output (one row per consecutive date).
def reopening_day(days: pd.Series, after: pd.Timestamp,
                  before: Optional[pd.Timestamp] = None) -> Optional[pd.Timestamp]:
    ahead = days.astype(int).rolling(SPAN_DAYS).sum().shift(-(SPAN_DAYS - 1))  # NaN where the span leaves the data
    found = days & (ahead >= SPAN_OPEN_DAYS) & (days.index >= after)
    if before is not None:
        found &= days.index < before
    return found.idxmax() if found.any() else None


# The last open day before `before` that ends SPAN_DAYS dates with at least SPAN_OPEN_DAYS open days; None if none.
def season_end(days: pd.Series, before: pd.Timestamp) -> Optional[pd.Timestamp]:
    behind = days.astype(int).rolling(SPAN_DAYS).sum()
    found = days & (behind >= SPAN_OPEN_DAYS) & (days.index < before)
    return found[found].index[-1] if found.any() else None


# A hall's seasons in its series before `until`: (reopening, season end) in time order, one per 1 June to 1 June
# year with a reopening. The end is None for a season still running at `until`.
def hall_seasons(series: pd.Series, until: pd.Timestamp) -> list[tuple[pd.Timestamp, Optional[pd.Timestamp]]]:
    days = open_days(series.loc[: until - STEP])
    boundaries = [pd.Timestamp(year=year, month=6, day=1) for year in range(days.index[0].year - 1, until.year + 1)]
    seasons = []
    for start, end in zip(boundaries, [*boundaries[1:], None]):
        reopened = reopening_day(days, start, end)
        if reopened is not None:
            seasons.append((reopened, None if end is None or end >= until else season_end(days, end)))
    return seasons


# A date as the task fields write it. The snapshot cutoff is always 00:00 UTC (scripts/snapshot_sensbee.py).
def _date(timestamp: pd.Timestamp) -> str:
    return timestamp.strftime("%Y-%m-%d")


# The January task set from a snapshot's raw frames and its cutoff `until` (header: the January hall rules).
# Weather stations keep their October task with the confirmatory period; parking is excluded (frozen protocol).
# Returns the tasks and one note per sensor: its status ("ok", "not reopened", "too short", "excluded") and, for a
# hall, its reopenings, season ends and window.
def january_tasks(frames: dict[str, pd.DataFrame],
                  until: pd.Timestamp) -> tuple[dict[str, SensorTask], dict[str, dict]]:
    until = pd.Timestamp(until)
    confirm_start = pd.Timestamp(CONFIRM_START)
    summer = pd.Timestamp(year=confirm_start.year, month=6, day=1)  # the closure before the period
    tasks: dict[str, SensorTask] = {}
    notes: dict[str, dict] = {}
    for name, task in TASKS.items():
        if task.kind == "regular":
            tasks[name] = dataclasses.replace(task, test_start=CONFIRM_START, test_end=_date(until))
            notes[name] = {"status": "ok"}
            continue
        if task.kind != "visitors":
            notes[name] = {"status": "excluded"}
            continue
        seasons = hall_seasons(target_series(frames[name], task), until)
        note = {"reopenings": [_date(start) for start, _ in seasons],
                "season_ends": [_date(end) for _, end in seasons if end is not None]}
        current = [start for start, _ in seasons if start >= summer]
        if not current:
            notes[name] = {"status": "not reopened", **note}
            continue
        start = max(confirm_start, current[0] + pd.Timedelta(days=HALL_CONTEXT_DAYS))
        note["window"] = [_date(start), _date(until)]
        if until - start < pd.Timedelta(days=MIN_WINDOW_DAYS):
            notes[name] = {"status": "too short", **note}
            continue
        closed = tuple((_date(end + pd.Timedelta(days=1)), _date(reopened), CLOSED_SEASON)
                       for (_, end), (reopened, _) in zip(seasons, seasons[1:]))
        tasks[name] = dataclasses.replace(task, test_start=_date(start), test_end=_date(until),
                                          exclusions=(*task.exclusions, *closed), train_start=_date(seasons[0][0]),
                                          season_start=_date(current[0]))
        notes[name] = {"status": "ok", **note}
    return tasks, notes


# Keep the bytes used to build the calendar, even if the file is replaced during a run.
@dataclass(frozen=True)
class OutageFile:
    name: str
    data: bytes

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.data).hexdigest()

    # The run record is itself pinned in the neighbour release inventory.
    def verify(self, record: dict) -> None:
        if (record.get("outages") or {}).get("sha256") != self.sha256:
            raise ValueError("OUTAGE FILE DOES NOT MATCH THE RUN")


# Read once at the entry point. Direct calls can still supply a path.
def read_outages(path: Path | OutageFile | None) -> OutageFile:
    if path is None:
        raise ValueError("JANUARY REQUIRES AN OUTAGE FILE")
    if isinstance(path, OutageFile):
        return path
    return OutageFile(Path(path).name, Path(path).read_bytes())


# Reads the outage inventory of a snapshot: {"snapshot_id": ..., "outages": [{"sensors": [...], "start": ..., "end": ...,
# "reason": ..., "evidence": ...}]}. Times are naive UTC, [start, end). An empty list is a valid inventory: it states that
# nothing was found. Returns (start, end, reason) entries per sensor.
# Refuses anything incomplete, so a typo can't silently leave an outage in the scores.
def load_outages(path: Path | OutageFile, snapshot_id: str, sensors: tuple[str, ...]) -> dict[str, tuple]:
    inventory = json.loads(read_outages(path).data)
    if (not isinstance(inventory, dict) or set(inventory) != {"snapshot_id", "outages"}
            or inventory["snapshot_id"] != snapshot_id or not isinstance(inventory["outages"], list)):
        raise ValueError(f"OUTAGE FILE IS NOT FOR SNAPSHOT {snapshot_id}")
    found: dict[str, list] = {}
    for entry in inventory["outages"]:
        fields = ("start", "end", "reason", "evidence")
        if (not isinstance(entry, dict) or set(entry) != {"sensors", *fields}
                or not isinstance(entry["sensors"], list) or not entry["sensors"]
                or not all(isinstance(s, str) for s in entry["sensors"])
                or not all(isinstance(entry[k], str) and entry[k].strip() for k in fields)):
            raise ValueError(f"INCOMPLETE OUTAGE ENTRY {entry}")
        try:
            start, end = pd.Timestamp(entry["start"]), pd.Timestamp(entry["end"])
        except ValueError as exc:
            raise ValueError(f"INVALID OUTAGE TIMES: {entry}") from exc
        if start.tzinfo or end.tzinfo or not start < end:
            raise ValueError(f"OUTAGE NEEDS NAIVE UTC TIMES WITH start < end: {entry}")
        unknown = set(entry["sensors"]) - set(sensors)
        if unknown:
            raise ValueError(f"UNKNOWN SENSORS IN OUTAGE FILE: {sorted(unknown)}")
        for sensor in entry["sensors"]:
            found.setdefault(sensor, []).append((entry["start"], entry["end"], entry["reason"]))
    return {sensor: tuple(entries) for sensor, entries in found.items()}


# The tasks with the outages of the file added to their exclusions. A sensor without a task (e.g. a hall that hasn't
# reopened) has nothing to exclude.
def with_outages(tasks: dict[str, SensorTask], outages: dict[str, tuple]) -> dict[str, SensorTask]:
    return {name: dataclasses.replace(task, exclusions=(*task.exclusions, *outages.get(name, ())))
            for name, task in tasks.items()}


# The tasks of a named task set (TASK_SETS) and their notes. "october" is TASKS and "external" EXTERNAL_TASKS, with
# no notes; "january" is built from the snapshot in snapshot_dir and its manifest's cutoff ("until"), see
# january_tasks. "external_january" is EXTERNAL_TASKS on [CONFIRM_START, cutoff).
# outages: the outage file of a LATER_SETS snapshot (load_outages).
def task_set(name: str, snapshot_dir: Path, outages: Path | OutageFile | None = None, *,
             frames: dict[str, pd.DataFrame] | None = None) -> tuple[dict[str, SensorTask], dict[str, dict]]:
    if outages is not None and name not in LATER_SETS:
        raise ValueError(f"TASK SET {name} HAS FIXED EXCLUSIONS AND TAKES NO OUTAGE FILE")
    if name == "seasons":
        return seasonal_tasks(season_network(snapshot_dir)), {}
    if name == "october":
        return TASKS, {}
    if name == "external":
        return EXTERNAL_TASKS, {}
    if name in LATER_SETS:
        manifest = json.loads((Path(snapshot_dir) / MANIFEST_NAME).read_text())
        until = pd.Timestamp(manifest["until"])
        if name == "january":
            if frames is None:
                frames = load_snapshot(Path(snapshot_dir))
            known, (tasks, notes) = TASKS, january_tasks(frames, until)
        else:
            known, notes = EXTERNAL_TASKS, {}
            tasks = {sensor: dataclasses.replace(task, test_start=CONFIRM_START, test_end=_date(until))
                     for sensor, task in EXTERNAL_TASKS.items()}
        if outages is not None:
            tasks = with_outages(tasks, load_outages(outages, manifest["snapshot_id"], tuple(known)))
        return tasks, notes
    raise ValueError(f"UNKNOWN TASK SET {name}")


# Both networks use their original October manifests, irrespective of directory names.
SEASON_NETWORKS = {
    "9e091e7b88ba2ed3891437b7edbdf7f7e0b29c4e5529f98bbdd93376a26a9366": "october",
    "74e5202a828dbf940148c2c9c42384742fcb8be5a37abc87af49c98959aeaeec": "external",
}
SEASON_GRID = (1, 2, 3, 4, 5, 7, 10, 14, 28)
SPARSE = ("chronos_bolt_base", "timesfm25", "tirex", "moirai2_small")
SIMPLE = ("ag_naive", "ag_snaive96", "ag_snaive672", "sf_mstl_arima", "ag_savg672")
RECENT = "mask0_chronos2_recent_t0.3"


# Resolve existing redirects before creating any directories. Check filesystem identity
# too, since the checkout and input paths can have other spellings on a case-insensitive volume.
def check_season_output(out: Path, *inputs: Path) -> Path:
    from benchmark.snapshot import PROJECT_ROOT

    dest = Path(out).resolve()
    existing = [p for p in (dest, *dest.parents) if p.exists()]
    for root in (PROJECT_ROOT, *inputs):
        if dest.is_relative_to(Path(root).resolve()) or any(p.samefile(root) for p in existing):
            raise ValueError(f"PROTECTED SEASONAL OUTPUT DESTINATION {out}")
    return dest


# Resolve before any sensor selection.
def season_network(snapshot: Path) -> str:
    from benchmark.snapshot import sha256_file

    network = SEASON_NETWORKS.get(sha256_file(Path(snapshot) / MANIFEST_NAME))
    if not network:
        raise ValueError("UNRECOGNIZED SEASONAL SNAPSHOT MANIFEST")
    return network


# End each historical test at the original validation boundary.
def seasonal_tasks(network: str) -> dict[str, SensorTask]:
    from dataclasses import replace

    result = {}
    for sensor, task in (EXTERNAL_TASKS if network == "external" else TASKS).items():
        if task.secondary:
            continue
        hall = task.kind == "visitors"
        result[sensor] = replace(task, test_start="2025-11-08" if hall else "2025-11-01",
                                 test_end=_date(period_bounds(task, "validation")[0]),
                                 season_start="2025-10-11" if hall else None)
    return result


# Each entry represents one complete job with its own validity union.
def season_jobs(roster: dict) -> dict:
    weather = tuple(s for s, t in roster.items() if t.kind == "regular")
    halls = tuple(s for s in roster if s not in weather)
    jobs = {m: (tuple(roster), (28,)) for m in SIMPLE}
    jobs.update({m: (tuple(roster), (1, 7, 28)) for m in SPARSE})
    jobs["chronos2"] = tuple(roster), SEASON_GRID
    jobs["chronos2+sun"] = weather, SEASON_GRID
    jobs["chronos2+stations"] = weather, (1, 28)
    if halls:
        jobs["chronos2+cal_open"] = halls, (1, 28)
        jobs[RECENT] = halls, (28,)
    return jobs
