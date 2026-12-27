# Replays the self-correcting bands (benchmark/feedback.py) over a period, one sensor and recipe at a time.
#
# Two separate histories, which never share state:
# - "benchmark": forecasts exist at the origins of the stored harness runs, whose rules look at the whole period
#   (complete targets, listed outages). It reproduces the stored research population.
# - "causal": every 00, 06, 12 and 18 UTC of the period is attempted with what was known then. A later gap, a later
#   outage report or an unfinished horizon never removes an earlier forecast.
#
# At each scheduled time the replay first resolves the finished buckets of earlier forecasts, then updates every
# variant once, then issues. A skipped or failed issue still updates.
#
# What a causal issue may see comes from Feed.before(), which cuts the data at the issue time. issue_inputs() gets
# that cut and the outages known by then, and nothing else.
#
# Outages are facts with a date on which they became known (load_availability). From that date on, the affected
# buckets give no feedback and the next 24 hours of issues are skipped. Before it, nothing changes, because nobody
# knew. A fact whose date can't be established stops the causal history at its start: no guess is made.
#
# Availability is by event time: a bucket is available when it ends. The snapshots hold no arrival times.

import dataclasses
import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from benchmark import covariates as cov, onboarding_inputs as stored, tasks
from benchmark.bands import widen
from benchmark.feedback import (
    RECIPES, Contribution, State, advance, carries, completed, continue_state, counted, decode_state, encode_state,
    initial_state, widen_steps,
)
from benchmark.metrics import seasonal_scale
from benchmark.models.mask_models import closed_steps
from benchmark.report import OPEN_CONTEXT_DAYS, OPEN_THRESHOLD, QUANTILE_COLUMNS
from benchmark.snapshot import BUCKET_FREQ, BUCKETS_PER_DAY, MANIFEST_NAME, bucket_15min, sha256_file
from benchmark.tasks import (
    BUCKET_MINUTES, CONTEXT_DAYS, GUARD, HALL_CONTEXT_DAYS, HORIZON, MIN_CONTEXT_COVERAGE, ORIGIN_FREQ,
    QUANTILE_LEVELS, SEASON, STEP, SensorTask,
)
from src.data_access.data_loader import fill_event_series

logger = logging.getLogger(__name__)

SCHEMA = 2
TRAJECTORIES = ("benchmark", "causal")
PERIODS = ("validation", "test")
LATER = "january"  # the period after the October snapshot, with the tasks of task set "january"
CONTEXT = 28  # days, for every recipe
STATIONS = "chronos2+stations"
MASK = "mask0_chronos2_recent_t0.3"
LOW, HIGH = QUANTILE_LEVELS.index(0.1), QUANTILE_LEVELS.index(0.9)


# The sensors of each recipe: plain on every main sensor, stations on the weather stations, the mask on the halls.
def populations() -> dict[str, tuple[str, ...]]:
    main = {name: task for name, task in tasks.TASKS.items() if not task.secondary}
    weather = tuple(name for name, task in main.items() if task.kind == "regular")
    halls = tuple(name for name, task in main.items() if task.kind == "visitors")
    return {"chronos2": (*weather, *halls), STATIONS: weather, MASK: halls}


# Every scheduled issue time in [start, end): 00, 06, 12 and 18 UTC.
def scheduled_issues(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start).ceil(ORIGIN_FREQ), end, freq=ORIGIN_FREQ, inclusive="left")


# The season a window belongs to: the 1 June to 1 June year for a hall, "" for a sensor without seasons.
def season_of(kind: str, start: pd.Timestamp) -> str:
    return str(_summer(start).year) if kind == "visitors" else ""


# The last 1 June at or before a time: the lower bound of the search for a hall's reopening (protocol P1).
def _summer(now: pd.Timestamp) -> pd.Timestamp:
    june = pd.Timestamp(year=now.year, month=6, day=1)
    return june if june <= now else pd.Timestamp(year=now.year - 1, month=6, day=1)


# --- Outage knowledge ---------------------------------------------------------------------------------------------

# One outage [start, end) of a sensor, when it became known, and when its end became known. Both dates are None when
# they can't be established.
@dataclass(frozen=True)
class Outage:
    sensor: str
    start: pd.Timestamp
    end: pd.Timestamp
    known_at: Optional[pd.Timestamp]
    end_known_at: Optional[pd.Timestamp]


# The outage facts of a snapshot and the SHA-256 of their file.
@dataclass(frozen=True)
class Availability:
    outages: tuple[Outage, ...]
    sha256: str

    # The outage intervals of a sensor as known at `now`. An outage whose end isn't known yet runs up to `now`.
    def known(self, sensor: str, now: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        return [(o.start, o.end if o.end_known_at <= now else max(o.start, now)) for o in self.outages
                if o.sensor == sensor and o.known_at is not None and o.known_at <= now]

    # True once `now` is past the start of an outage of the sensor whose date of knowledge is not established. For a
    # hall this ends with the season: the next one starts from the fixed factors and its inputs see nothing older.
    def unresolved(self, sensor: str, now: pd.Timestamp) -> bool:
        kind = tasks.TASKS[sensor].kind
        return any(o.sensor == sensor and o.known_at is None and o.start < now
                   and season_of(kind, o.start) == season_of(kind, now) for o in self.outages)


# Reads the outage facts: {"snapshot_id": ..., "outages": [{"sensors": [...], "start", "end", "known_at",
# "end_known_at", "reason", "evidence"}]}. Times are naive UTC; the two dates of knowledge may both be null.
# Every exclusion of the benchmark tasks must be listed for its sensor, so that an outage can't be left out silently.
def load_availability(path: Path, snapshot_id: str) -> Availability:
    data = Path(path).read_bytes()
    inventory = json.loads(data)
    if (not isinstance(inventory, dict) or set(inventory) != {"snapshot_id", "outages"}
            or inventory["snapshot_id"] != snapshot_id or not isinstance(inventory["outages"], list)):
        raise ValueError(f"AVAILABILITY FILE IS NOT FOR SNAPSHOT {snapshot_id}")
    main = {name: task for name, task in tasks.TASKS.items() if not task.secondary}
    found = []
    for entry in inventory["outages"]:
        fields = {"sensors", "start", "end", "known_at", "end_known_at", "reason", "evidence"}
        if (not isinstance(entry, dict) or set(entry) != fields or not isinstance(entry["sensors"], list)
                or not entry["sensors"] or not set(entry["sensors"]) <= set(main)
                or not all(isinstance(entry[k], str) and entry[k].strip() for k in ("reason", "evidence"))
                or (entry["known_at"] is None) != (entry["end_known_at"] is None)):
            raise ValueError(f"INVALID AVAILABILITY ENTRY {entry}")
        times = [None if entry[k] is None else pd.Timestamp(entry[k])
                 for k in ("start", "end", "known_at", "end_known_at")]
        if any(t is not None and t.tzinfo for t in times) or None in times[:2] or not times[0] < times[1]:
            raise ValueError(f"AVAILABILITY NEEDS NAIVE UTC TIMES WITH start < end: {entry}")
        if times[2] is not None and not times[2] <= times[3]:
            raise ValueError(f"THE END OF AN OUTAGE IS KNOWN BEFORE THE OUTAGE: {entry}")
        found += [Outage(sensor, *times) for sensor in entry["sensors"]]
    listed = {(o.sensor, o.start, o.end) for o in found}
    for name, task in main.items():
        for start, end, reason in task.exclusions:
            if (name, pd.Timestamp(start), pd.Timestamp(end)) not in listed:
                raise ValueError(f"NO AVAILABILITY ENTRY for {name} {start} to {end} ({reason})")
    return Availability(tuple(sorted(found, key=lambda o: (o.sensor, o.start))), hashlib.sha256(data).hexdigest())


# --- The later period ---------------------------------------------------------------------------------------------

# Stops unless the later snapshot holds the same rows as the earlier one before its cutoff `until`: for every main
# sensor the same times and target values, each as often. Settings and states from other data would not fit.
def check_history(earlier: dict[str, pd.DataFrame], later: dict[str, pd.DataFrame], until: pd.Timestamp) -> None:
    for name, task in tasks.TASKS.items():
        if task.secondary:
            continue
        rows = []
        for frames in (earlier, later):
            frame = frames[name][frames[name]["created_at"] < until]
            values = pd.to_numeric(frame[task.column], errors="coerce").astype(float)
            rows.append(pd.DataFrame({"time": frame["created_at"], "value": values})
                        .sort_values(["time", "value"], ignore_index=True))
        if not rows[0].equals(rows[1]):
            raise ValueError(f"ROWS OF {name} BEFORE {until} DIFFER BETWEEN THE SNAPSHOTS")


# The later tasks of the main sensors, and the status of each main sensor without one (a hall that has not reopened
# or whose window is too short).
def later_tasks(snapshot: Path, outages: tasks.OutageFile,
                frames: dict[str, pd.DataFrame]) -> tuple[dict[str, SensorTask], dict[str, str]]:
    found, notes = tasks.task_set(LATER, snapshot, outages, frames=frames)
    return found, {name: notes[name]["status"] for name, task in tasks.TASKS.items()
                   if not task.secondary and name not in found}


# Stops unless the availability record and the scoring exclusions name the same outages of the main sensors: those of
# the tasks and those of the outage file.
def check_outages(availability: Availability, outages: tasks.OutageFile, snapshot_id: str) -> None:
    listed = tasks.load_outages(outages, snapshot_id, tuple(tasks.TASKS))
    scored = {(name, pd.Timestamp(start), pd.Timestamp(end)) for name, task in tasks.TASKS.items() if not task.secondary
              for start, end, _ in (*task.exclusions, *listed.get(name, ()))}
    differing = scored ^ {(o.sensor, o.start, o.end) for o in availability.outages}
    if differing:
        raise ValueError(f"OUTAGE FILE AND AVAILABILITY FILE DIFFER: {sorted(differing)}")


# --- What an issue may see ----------------------------------------------------------------------------------------

# The observed 15-min buckets of a sensor (and of its neighbours) that ended by the issue time, unfilled.
@dataclass(frozen=True)
class Prefix:
    sensor: str
    kind: str
    target: pd.Series
    neighbours: dict[str, pd.Series]


# The whole record of one sensor. Only before() is meant for an issue; truth() is for scoring.
class Feed:
    def __init__(self, frames: dict[str, pd.DataFrame], sensor: str, task: SensorTask, recipe: str):
        self.sensor, self.task = sensor, task
        self._target = bucket_15min(frames[sensor], task.column, task.aggregation)
        stations = populations()[STATIONS] if recipe == STATIONS else ()
        self._neighbours = {name: bucket_15min(frames[name], tasks.TASKS[name].column, tasks.TASKS[name].aggregation)
                            for name in stations if name != sensor}

    # Everything that ended by the issue time. A bucket label is its start.
    def before(self, issue: pd.Timestamp) -> Prefix:
        last = issue - STEP
        return Prefix(self.sensor, self.task.kind, self._target.loc[:last],
                      {name: values.loc[:last] for name, values in self._neighbours.items()})

    # The target up to `end` with the task's exclusions blanked: the outcomes used for scoring.
    def truth(self, end: pd.Timestamp) -> pd.Series:
        series = history(self.before(end), end)
        series[tasks._excluded(series.index, self.task)] = np.nan
        return series


# The target grid from the first bucket to the last one that ended by the issue time. A hall gets the event fill, up
# to that bucket and not to the last event, so that a silent evening is already zero. Weather keeps its gaps.
def history(prefix: Prefix, issue: pd.Timestamp) -> pd.Series:
    if len(prefix.target) and prefix.target.index[-1] > issue - STEP:
        raise ValueError(f"INPUT REACHES THE ISSUE TIME {issue}")
    if prefix.target.empty:
        return prefix.target.copy()
    grid = pd.date_range(prefix.target.index[0], issue - STEP, freq=BUCKET_FREQ)
    series = prefix.target.reindex(grid)
    return fill_event_series(series, BUCKET_MINUTES) if prefix.kind == "visitors" else series


# The decision for one scheduled time. reason is "ok" or why nothing is issued. digest identifies every input byte.
@dataclass(frozen=True)
class IssueInputs:
    reason: str
    context: Optional[pd.Series] = None
    covariates: Optional[pd.DataFrame] = None
    open_steps: Optional[np.ndarray] = None
    digest: str = ""


# The first day of a hall's running season as known at the issue time, or None. Only complete UTC days count, so a
# reopening is known once its seven days are over.
def _reopened(series: pd.Series, issue: pd.Timestamp) -> Optional[pd.Timestamp]:
    days = tasks.open_days(series.loc[: issue.normalize() - STEP])
    return tasks.reopening_day(days, _summer(issue))


# Why nothing can be issued with this past, or "ok". The benchmark's rules, without their future half.
def _reason(series: pd.Series, issue: pd.Timestamp, kind: str,
            outages: list[tuple[pd.Timestamp, pd.Timestamp]]) -> str:
    def observed(days: int) -> float:
        return float(series.reindex(pd.date_range(end=issue - STEP, periods=days * BUCKETS_PER_DAY,
                                                  freq=BUCKET_FREQ)).notna().mean())

    if any(start < issue and end > issue - GUARD for start, end in outages):
        return "known_outage"
    if series.empty or issue - pd.Timedelta(days=CONTEXT) < series.index[0]:
        return "short_history"
    if observed(1) < 1:
        return "recent_gap"
    if min(observed(days) for days in CONTEXT_DAYS) < MIN_CONTEXT_COVERAGE:
        return "low_coverage"
    if kind == "visitors":
        reopened = _reopened(series, issue)
        if reopened is None:
            return "hall_closed"
        if issue < reopened + pd.Timedelta(days=HALL_CONTEXT_DAYS):
            return "short_season"
    return "ok"


# The covariate window of the stations recipe: the sun columns are known through the whole horizon, the neighbours
# only up to the issue time. The grid runs past the last observation, so the horizon is always there.
def _stations_window(prefix: Prefix, grid: pd.DatetimeIndex, issue: pd.Timestamp,
                     context: pd.Series) -> pd.DataFrame:
    index = pd.date_range(grid[0], issue + GUARD - STEP, freq=BUCKET_FREQ)
    columns = cov.sun_columns(index)
    kinds = dict.fromkeys(columns, "known")
    for name, values in prefix.neighbours.items():
        columns[f"temperature_{name}"] = values.reindex(index).to_numpy()
        kinds[f"temperature_{name}"] = "past"
    return cov.covariate_window(pd.DataFrame(columns, index=index), kinds, issue, context.index)


# The open steps of a forecast by the independent 28-day opening mask. Every step of a sensor without closures.
def opening_mask(context: pd.Series, kind: str) -> np.ndarray:
    if kind != "visitors":
        return np.ones(HORIZON, dtype=bool)
    return ~closed_steps(context.iloc[-OPEN_CONTEXT_DAYS * BUCKETS_PER_DAY:], HORIZON, OPEN_THRESHOLD)


# The inputs of one issue, from the past alone. outages: the intervals known at the issue time (Availability.known).
def issue_inputs(prefix: Prefix, issue: pd.Timestamp, recipe: str,
                 outages: list[tuple[pd.Timestamp, pd.Timestamp]]) -> IssueInputs:
    series = history(prefix, issue)
    reason = _reason(series, issue, prefix.kind, outages)
    if reason != "ok":
        return IssueInputs(reason)
    context = tasks.context_window(series, issue, CONTEXT * BUCKETS_PER_DAY)
    window = _stations_window(prefix, series.index, issue, context) if recipe == STATIONS else None
    open_steps = opening_mask(context, prefix.kind)
    digest = hashlib.sha256(f"{recipe}|{prefix.sensor}|{issue.isoformat()}|".encode())
    digest.update(context.index.asi8.tobytes() + context.to_numpy(dtype=float).tobytes() + open_steps.tobytes())
    if window is not None:
        digest.update("|".join(window.columns).encode() + window.to_numpy(dtype=float).tobytes())
    return IssueInputs("ok", context, window, open_steps, digest.hexdigest())


# --- The replay ---------------------------------------------------------------------------------------------------

# A forecast with steps that have no outcome yet. served: the factors of each arm when it was issued.
@dataclass(frozen=True)
class Pending:
    issue: pd.Timestamp
    raw: np.ndarray
    open_steps: np.ndarray
    served: dict[str, tuple[float, ...]]
    steps: tuple[int, ...]


# Where one history of one sensor and recipe stands: everything needed to go on.
@dataclass(frozen=True)
class Position:
    identity: dict
    season: str
    states: dict[str, State]
    pending: tuple[Pending, ...] = ()
    clock: Optional[pd.Timestamp] = None


# What a replay recorded. raw and served hold each issued forecast and the factors each arm gave it.
@dataclass
class Log:
    issues: list[dict] = field(default_factory=list)
    contributions: list[dict] = field(default_factory=list)
    trajectory: list[dict] = field(default_factory=list)
    raw: dict = field(default_factory=dict)
    open_steps: dict = field(default_factory=dict)
    served: dict = field(default_factory=dict)


# The name of a variant with its setting, e.g. "online-3:0.05", "window:28", "fixed".
def arm(variant: str, setting: Optional[float] = None) -> str:
    return variant if setting is None else f"{variant}:{setting:g}"


# The variant and setting of an arm name.
def parse_arm(name: str) -> tuple[str, Optional[float]]:
    variant, separator, setting = name.partition(":")
    return variant, float(setting) if separator else None


# A position without any feedback, for the named arms. They are kept in name order, as a checkpoint stores them, so a
# restart logs its rows in the same order.
def start_position(identity: dict, recipe: str, arms: list[str], season: str,
                   start: Optional[float] = None) -> Position:
    return Position(identity, season, {name: initial_state(recipe, *parse_arm(name), start=start, season=season)
                                       for name in sorted(arms)})


# The position at the start of the next window. Forecasts still waiting for outcomes carry over with the state, or
# are dropped with it.
def continue_position(position: Position, previous_end: pd.Timestamp, next_start: pd.Timestamp,
                      season: str) -> Position:
    carried = carries(previous_end, next_start, position.season, season)
    return dataclasses.replace(
        position, season=season, pending=position.pending if carried else (),
        clock=position.clock if carried else None,
        states={name: continue_state(state, previous_end, next_start, season)
                for name, state in position.states.items()})


# The position with only the named arms, e.g. the picked ones out of all candidates.
def keep_arms(position: Position, arms: list[str]) -> Position:
    return dataclasses.replace(
        position, states={name: position.states[name] for name in sorted(arms)},
        pending=tuple(dataclasses.replace(f, served={name: f.served[name] for name in sorted(arms)})
                      for f in position.pending))


# Splits the waiting steps by what is known at `now`. observations: the target as known at `now`, NaN where a bucket
# is missing or its sensor was known to be down.
# Returns the resolved (forecast, step, outcome) and the forecasts still waiting. A finished bucket without an outcome
# keeps waiting: a late value can still arrive.
def resolve_pending(pending: tuple[Pending, ...], observations: pd.Series,
                    now: pd.Timestamp) -> tuple[list[tuple[Pending, int, float]], tuple[Pending, ...]]:
    resolved, waiting = [], []
    for forecast in pending:
        done = [step for step in forecast.steps if completed(forecast.issue, step, now)]
        values = observations.reindex([forecast.issue + (step - 1) * STEP for step in done]).to_numpy(dtype=float)
        found = {step: y for step, y in zip(done, values) if np.isfinite(y)}
        resolved += [(forecast, step, y) for step, y in found.items()]
        left = tuple(step for step in forecast.steps if step not in found)
        if left:
            waiting.append(dataclasses.replace(forecast, steps=left))
    return resolved, tuple(waiting)


# An interval with a provisional end masks feedback but cannot retire a step beyond the actual end.
@dataclass(frozen=True)
class Observations:
    values: pd.Series
    hall: bool
    unavailable: tuple = ()
    terminal: tuple = ()


# Remove only completed steps of confirmed outages. Late or provisionally missing values can still arrive.
def _retire(pending: tuple[Pending, ...], now: pd.Timestamp, terminal: tuple, log: Log) -> tuple[Pending, ...]:
    kept = []
    for forecast in pending:
        steps = []
        for step in forecast.steps:
            target = forecast.issue + (step - 1) * STEP
            if target + STEP <= now and any(start <= target < end for start, end in terminal):
                log.contributions.append({"issue": forecast.issue, "step": step, "arm": "", "update": now,
                                          "y": np.nan, "open": bool(forecast.open_steps[step - 1]),
                                          "low": np.nan, "high": np.nan, "miss": None, "reason": "unavailable"})
            else:
                steps.append(step)
        if steps:
            kept.append(dataclasses.replace(forecast, steps=tuple(steps)))
    return tuple(kept)


# The contributions of the resolved steps for each arm, judged on the band that arm served, and their log rows. A
# step that can't give feedback gets one row for all arms.
def _contributions(resolved: list, arms: list[str], now: pd.Timestamp, hall: bool) -> tuple[dict[str, list], list[dict]]:
    out: dict[str, list] = {name: [] for name in arms}
    rows = []
    by_issue: dict = {}
    for forecast, step, y in resolved:
        by_issue.setdefault(forecast.issue, (forecast, []))[1].append((step, y))
    for issue, (forecast, steps) in by_issue.items():
        eligible = counted(forecast.raw, forecast.open_steps, hall=hall)
        deciles = [tuple(row) for row in forecast.raw.tolist()]
        for step, y in steps:
            if not eligible[step - 1]:
                rows.append({"issue": issue, "step": step, "arm": "", "update": now, "y": y,
                             "open": bool(forecast.open_steps[step - 1]), "low": np.nan, "high": np.nan, "miss": None,
                             "reason": "zero_band" if forecast.open_steps[step - 1] else "closed"})
        for name in arms:
            wide = widen_steps(forecast.raw, QUANTILE_LEVELS, forecast.served[name])
            low, high = wide[:, LOW].tolist(), wide[:, HIGH].tolist()
            for step, y in steps:
                if eligible[step - 1]:
                    c = Contribution(issue, step, y, low[step - 1], high[step - 1], deciles[step - 1])
                    out[name].append(c)
                    rows.append({"issue": issue, "step": step, "arm": name, "update": now, "y": y, "open": True,
                                 "low": c.low, "high": c.high, "miss": not c.low <= y <= c.high, "reason": "counted"})
    return out, rows


# Replays one sensor and recipe over the scheduled times of [start, end). Times up to the position's clock are done
# already and are left out, so a restart gives exactly the rest.
# - decide(issue) -> IssueInputs: whether to issue, and the opening mask.
# - observe(now) -> Observations with the known target and outages, or None when the history must stop.
# - forecast(issue, inputs) -> (raw deciles [HORIZON, levels] in rising order, "ok", "fallback" or "failed").
def replay(position: Position, start: pd.Timestamp, end: pd.Timestamp, decide: Callable, observe: Callable,
           forecast: Callable, after: Optional[Callable[[Position], None]] = None) -> tuple[Position, Log]:
    log, stopped = Log(), False
    for now in scheduled_issues(start, end):
        if position.clock is not None and now <= position.clock:
            continue
        observations = None if stopped else observe(now)
        if observations is None:
            stopped = True
            log.issues.append({"issue": now, "outcome": "blocked", "reason": "unresolved_outage", "input_sha256": "",
                               "forecast_sha256": ""})
            continue
        resolved, pending = resolve_pending(position.pending, observations.values, now)
        if observations.terminal:
            pending = _retire(pending, now, observations.terminal, log)
        contributions, rows = _contributions(resolved, list(position.states), now, observations.hall)
        log.contributions += rows
        states = {}
        for name, state in position.states.items():
            states[name], audit = advance(state, now, contributions[name], unavailable=observations.unavailable)
            log.trajectory += [{"arm": name, "time": now, **row} for row in audit]
        inputs = decide(now)
        row = {"issue": now, "outcome": "skipped", "reason": inputs.reason, "input_sha256": inputs.digest,
               "forecast_sha256": ""}
        if inputs.reason == "ok":
            raw, status = forecast(now, inputs)
            row["outcome"], row["reason"] = ("failed", "forecast_failed") if status == "failed" else ("issued", status)
            if status != "failed":
                raw = np.asarray(raw, dtype=float)
                if (raw.shape != (HORIZON, len(QUANTILE_LEVELS)) or not np.isfinite(raw).all()
                        or (np.diff(raw, axis=1) < 0).any()):
                    raise ValueError(f"INVALID FORECAST at {now}")
                served = {name: state.factors for name, state in states.items()}
                pending = (*pending, Pending(now, raw, inputs.open_steps, served, tuple(range(1, HORIZON + 1))))
                log.raw[now], log.open_steps[now], log.served[now] = raw, inputs.open_steps, served
                row["forecast_sha256"] = hashlib.sha256(raw.tobytes()).hexdigest()
        log.issues.append(row)
        position = dataclasses.replace(position, states=states, pending=pending, clock=now)
        if after is not None:
            after(position)
    return position, log


# Log rows of the steps without an outcome after the last update: "no_outcome" when that update found none for a
# finished bucket, "pending" when the bucket ends later.
def waiting_rows(position: Position) -> list[dict]:
    return [{"issue": f.issue, "step": step, "arm": "", "update": pd.NaT, "y": np.nan,
             "open": bool(f.open_steps[step - 1]), "low": np.nan, "high": np.nan, "miss": None,
             "reason": "no_outcome" if completed(f.issue, step, position.clock) else "pending"}
            for f in position.pending for step in f.steps]


# decide() and observe() of the causal history of one sensor and recipe.
def causal(feed: Feed, recipe: str, availability: Availability) -> tuple[Callable, Callable]:
    def decide(now: pd.Timestamp) -> IssueInputs:
        return issue_inputs(feed.before(now), now, recipe, availability.known(feed.sensor, now))

    def observe(now: pd.Timestamp) -> Optional[Observations]:
        if availability.unresolved(feed.sensor, now):
            return None
        series = history(feed.before(now), now)
        known = tuple(availability.known(feed.sensor, now))
        terminal = tuple((o.start, o.end) for o in availability.outages
                         if o.sensor == feed.sensor and o.end_known_at is not None and o.end_known_at <= now)
        for start, end in known:
            series[(series.index >= start) & (series.index < end)] = np.nan
        return Observations(series, feed.task.kind == "visitors", known, terminal)

    return decide, observe


# decide() and observe() of the benchmark history: the harness's own origin table, computed with the contexts the
# stored run checked. The last three scheduled times are no candidates there.
def benchmark(feed: Feed, period: str, context_days: tuple[int, ...]) -> tuple[Callable, Callable]:
    task = feed.task
    series = history(feed.before(feed._target.index[-1] + STEP), feed._target.index[-1] + STEP)
    table = tasks.origin_table(series, task, period, context_days).set_index("origin")["reason"]

    def decide(now: pd.Timestamp) -> IssueInputs:
        reason = table.get(now, "no_full_horizon")
        if reason != "ok":
            return IssueInputs(reason)
        return IssueInputs("ok", open_steps=opening_mask(
            tasks.context_window(series, now, CONTEXT * BUCKETS_PER_DAY), task.kind))

    def observe(now: pd.Timestamp) -> Observations:
        return Observations(history(feed.before(now), now), task.kind == "visitors")

    return decide, observe


# --- Saved positions ----------------------------------------------------------------------------------------------

# A JSON text with sorted keys and one form per value.
def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


# A position as plain JSON values. Forecasts and factors keep every digit.
def encode_position(position: Position) -> dict:
    return {"schema": SCHEMA, "identity": position.identity, "season": position.season,
            "clock": None if position.clock is None else position.clock.isoformat(),
            "states": {name: encode_state(state) for name, state in position.states.items()},
            "pending": [{"issue": f.issue.isoformat(), "raw": f.raw.tolist(), "open": f.open_steps.tolist(),
                         "served": {name: list(v) for name, v in f.served.items()}, "steps": list(f.steps)}
                        for f in position.pending]}


# The file content of a checkpoint: the position and the hash of its JSON text.
def checkpoint_text(position: Position) -> str:
    body = canonical(encode_position(position))
    return f'{{"sha256":"{hashlib.sha256(body.encode()).hexdigest()}","position":{body}}}\n'


# Saves a position. The file is written next to its final name and then renamed, so an interruption leaves either
# the previous checkpoint or the new one, never a mix of a new factor and old counts.
def checkpoint(path: Path, position: Position) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w") as stream:
        stream.write(checkpoint_text(position))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(partial, path)


# Loads a checkpoint. identity: the values its identity must have (trajectory, sensor, recipe, snapshot, ...).
def resume(path: Path, identity: dict, expected_sha256: Optional[str] = None) -> Position:
    data = Path(path).read_bytes()
    record = json.loads(data)
    body = record["position"]
    if hashlib.sha256(canonical(body).encode()).hexdigest() != record["sha256"]:
        raise ValueError(f"CHECKPOINT {Path(path).name} IS DAMAGED")
    if body["schema"] != SCHEMA:
        raise ValueError(f"CHECKPOINT SCHEMA {body['schema']} IS NOT {SCHEMA}")
    wrong = sorted(k for k, v in identity.items() if body["identity"].get(k) != v)
    if wrong:
        raise ValueError(f"CHECKPOINT {Path(path).name} IS FROM ANOTHER REPLAY: {wrong} differ")
    if expected_sha256 is not None and hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"CHECKPOINT {path.name} DIFFERS FROM THE APPROVED STATE")
    states = {name: decode_state(state) for name, state in body["states"].items()}
    if any(arm(s.variant, s.setting) != name or s.season != body["season"] for name, s in states.items()):
        raise ValueError(f"CHECKPOINT {Path(path).name} HAS MISPLACED STATES")
    return Position(body["identity"], body["season"], states,
                    tuple(Pending(pd.Timestamp(f["issue"]), np.array(f["raw"], dtype=float),
                                  np.array(f["open"], dtype=bool), {k: tuple(v) for k, v in f["served"].items()},
                                  tuple(f["steps"])) for f in body["pending"]),
                    None if body["clock"] is None else pd.Timestamp(body["clock"]))


# --- Stored harness runs ------------------------------------------------------------------------------------------

# One sensor's forecasts of a stored run at one context: the valid origins and, per origin, raw deciles and status.
@dataclass(frozen=True)
class Cell:
    run_id: str
    origins: pd.DatetimeIndex
    raw: np.ndarray
    y: np.ndarray
    status: tuple[str, ...]
    context_days: tuple[int, ...]  # the contexts the run's calendar was checked with
    snapshot: dict

    # The stored forecast of an issue. An eligible issue that isn't stored is an error, never a skip.
    def forecast(self, issue: pd.Timestamp, _inputs: object = None) -> tuple[np.ndarray, str]:
        where = self.origins.get_indexer([issue])[0]
        if where < 0:
            raise ValueError(f"NO STORED FORECAST for the eligible issue {issue}")
        return self.raw[where], self.status[where]


# The id and manifest hash of a snapshot, as the runs record them.
def snapshot_identity(snapshot: Path) -> dict:
    manifest = json.loads((Path(snapshot) / MANIFEST_NAME).read_text())
    return {"id": manifest["snapshot_id"], "manifest_sha256": sha256_file(Path(snapshot) / MANIFEST_NAME)}


# Checks the bytes of a run folder against the hashes of the source inventory and returns its record.
def _locked_record(folder: Path, files: dict[str, str]) -> dict:
    if set(files) != {"run.json", "metrics.csv", "origins.csv", "forecasts.csv.gz"}:
        raise ValueError(f"SOURCE {folder.name} NEEDS THE HASHES OF ITS FOUR FILES")
    for name, digest in files.items():
        if (folder / name).is_symlink() or not (folder / name).is_file():
            raise ValueError(f"INVALID SOURCE PATH for {folder.name}/{name}")
        if sha256_file(folder / name) != digest:
            raise ValueError(f"HASH MISMATCH for {folder.name}/{name}")
    record = json.loads((folder / "run.json").read_text())
    if record["run_id"] != folder.name or record["forecasts_sha256"] != files["forecasts.csv.gz"]:
        raise ValueError(f"RUN RECORD OF {folder.name} DOES NOT MATCH ITS FOLDER")
    return record


# A stored run after every check of the onboarding reader: clean code, snapshot, seed, settings, recipe, tasks, the
# rebuilt origin calendar, complete grids, targets, scales and recomputed scores. That reader works on the test
# window, so a validation run is checked with its own window in that place.
# later: the tasks and the outage file of the later period. The harness calls that period "test" of its task set.
# Returns the raw deciles per (sensor, context days), without the secondary sensor.
def read_run(folder: Path, files: dict[str, str], recipe: str, period: str, snapshot: Path,
             frames: dict[str, pd.DataFrame],
             later: Optional[tuple[dict[str, SensorTask], tasks.OutageFile]] = None) -> dict[tuple[str, int], Cell]:
    record = _locked_record(Path(folder), files)
    own, task_set, window = (tasks.TASKS, "october", period) if later is None else (later[0], LATER, "test")
    if record["model"] != recipe or record["period"] != window:
        raise ValueError(f"RUN {record['run_id']} IS {record['model']} ON {record['period']}, NOT {recipe} ON {period}")
    if later is not None:
        later[1].verify(record)
    stored._metadata({**record, "period": "test"}, snapshot_identity(snapshot), task_set, own)
    roster = {}
    for name in record["counts"]:
        start, end = tasks.period_bounds(own[name], window)
        roster[name] = dataclasses.replace(own[name], test_start=str(start), test_end=str(end))
    series = {name: tasks.target_series(frames[name], task) for name, task in roster.items()}
    stored._verify_covariates(record, roster, frames, series, task_set)
    stored._read(Path(folder), record, roster, series)
    rows = pd.read_csv(Path(folder) / "forecasts.csv.gz", parse_dates=["origin"], float_precision="round_trip")
    rows = rows.sort_values(["sensor", "context", "origin", "step"], ignore_index=True)
    cells = {}
    for (sensor, label), part in rows.groupby(["sensor", "context"], sort=False):
        if tasks.TASKS[sensor].secondary:
            continue
        cells[sensor, int(label[:-1])] = Cell(
            record["run_id"], pd.DatetimeIndex(part["origin"].iloc[::HORIZON]),
            part[QUANTILE_COLUMNS].to_numpy(dtype=float).reshape(-1, HORIZON, len(QUANTILE_LEVELS)),
            part["y"].to_numpy(dtype=float).reshape(-1, HORIZON), tuple(part["status"].iloc[::HORIZON]),
            tuple(record["context_days"]), record["snapshot"])
    logger.info(f"VERIFIED RUN {record['run_id']}: {len(cells)} cells")
    return cells


# The largest difference between a stored run widened here and the stored run the harness widened (28 days).
def fixed_parity(raw: dict[tuple[str, int], Cell], folder: Path, files: dict[str, str], recipe: str) -> dict:
    record = _locked_record(Path(folder), files)
    factor = RECIPES[recipe]
    if record["model"] != f"{recipe}_w{factor:g}" or record["model_params"].get("band_factor") != factor:
        raise ValueError(f"RUN {record['run_id']} IS NOT {recipe} WIDENED BY {factor}")
    if record["period"] != "validation" or record["context_days"] != [CONTEXT]:
        raise ValueError("FIXED REFERENCE NEEDS THE VALIDATION PERIOD AND 28 DAYS")
    params = {k: v for k, v in record["model_params"].items() if k != "band_factor"}
    stored._metadata({**record, "period": "test", "model": recipe, "model_params": params},
                     next(iter(raw.values())).snapshot, "october", tasks.TASKS)
    keys = ["sensor", "origin", "step"]
    wide = pd.read_csv(Path(folder) / "forecasts.csv.gz", parse_dates=["origin", "timestamp"],
                       float_precision="round_trip").sort_values(keys, ignore_index=True)
    if not (wide["timestamp"] == wide["origin"] + (wide["step"] - 1) * STEP).all():
        raise ValueError("FIXED REFERENCE TIMESTAMPS DIFFER FROM THE FORECAST GRID")
    if not (wide["context"] == f"{CONTEXT}d").all() or not np.isfinite(wide[QUANTILE_COLUMNS]).all().all():
        raise ValueError("INVALID FIXED REFERENCE CONTEXT OR DECILES")
    own = pd.concat([pd.DataFrame(widen(cell.raw, QUANTILE_LEVELS, factor).reshape(-1, len(QUANTILE_LEVELS)),
                                  columns=QUANTILE_COLUMNS).assign(
        sensor=sensor, origin=cell.origins.repeat(HORIZON), step=np.tile(np.arange(1, HORIZON + 1), len(cell.origins)),
        y=cell.y.ravel()) for (sensor, days), cell in raw.items() if days == CONTEXT])
    own = own.sort_values(keys, ignore_index=True)
    if any(not np.array_equal(own[k], wide[k]) for k in [*keys, "y"]):
        raise ValueError(f"KEYS OR TARGETS OF {record['run_id']} DIFFER FROM THE RAW RUN")
    difference = np.abs(own[QUANTILE_COLUMNS].to_numpy() - wide[QUANTILE_COLUMNS].to_numpy())
    return {"recipe": recipe, "factor": factor, "run_id": record["run_id"], "rows": len(own),
            "largest_difference": float(difference.max()),
            "largest_median_difference": float(difference[:, QUANTILE_LEVELS.index(0.5)].max())}


# The scale of one issue: the seasonal error over the 28 days before it, without the task's exclusions.
def issue_scale(truth: pd.Series, issue: pd.Timestamp, task: SensorTask) -> float:
    return seasonal_scale(tasks.scale_history(truth, issue, task), SEASON)


# Every scheduled time of a period for one sensor and recipe, with the decision of both histories. The two are
# computed apart: a missing stored forecast says nothing about whether the causal history issues.
def inventory(feed: Feed, recipe: str, period: str, cell: Cell, availability: Availability) -> list[dict]:
    bench, _ = benchmark(feed, period, cell.context_days)
    now_known, _ = causal(feed, recipe, availability)
    rows = []
    for now in scheduled_issues(*tasks.period_bounds(feed.task, period)):
        reason = "unresolved_outage" if availability.unresolved(feed.sensor, now) else now_known(now).reason
        found = bench(now).reason
        if (found == "ok") != (now in cell.origins):
            raise ValueError(f"STORED FORECASTS OF {feed.sensor}, {recipe} DIFFER FROM THE CALENDAR AT {now}")
        rows.append({"sensor": feed.sensor, "recipe": recipe, "period": period, "context_days": CONTEXT, "issue": now,
                     "benchmark": found, "causal": reason, "run_id": cell.run_id if found == "ok" else "",
                     "causal_source": "" if reason != "ok" else "stored, numerical path not established"
                     if found == "ok" else "missing"})
    return rows


# --- Forecasts at causal issue times ------------------------------------------------------------------------------

# Forecasts every admissible issue of a sensor and recipe on its own, in one call per issue. Returns the ledger (one
# row per scheduled time) and the raw deciles per issued forecast. limit: only the first admissible issues (timing).
def generate(feed: Feed, recipe: str, start: pd.Timestamp, end: pd.Timestamp, availability: Availability,
             forecaster: Callable, limit: Optional[int] = None) -> tuple[list[dict], dict]:
    from benchmark.runner import _predict
    decide, _ = causal(feed, recipe, availability)
    rows, raws = [], {}
    for now in scheduled_issues(start, end):
        blocked = availability.unresolved(feed.sensor, now)
        inputs = IssueInputs("unresolved_outage") if blocked else decide(now)
        row = {"sensor": feed.sensor, "recipe": recipe, "issue": now, "status": "blocked" if blocked else "skipped",
               "reason": inputs.reason, "input_sha256": inputs.digest, "crossed_steps": 0}
        if inputs.reason == "ok":
            if limit is not None and len(raws) >= limit:
                break
            try:
                quantiles, status = _predict(forecaster, [inputs.context], QUANTILE_LEVELS, 0,
                                             None if inputs.covariates is None else [inputs.covariates], retry=False)
            except Exception as exc:
                logger.warning("FORECAST FAILED FOR %s AT %s (%s)", feed.sensor, now, type(exc).__name__)
                quantiles, status = np.full((1, HORIZON, len(QUANTILE_LEVELS)), np.nan), ["failed"]
            row["status"], row["reason"] = status[0], "" if status[0] == "ok" else status[0]
            row["crossed_steps"] = int(np.any(np.diff(quantiles[0], axis=-1) < 0, axis=-1).sum())
            raws[now] = np.sort(quantiles[0], axis=-1)
        rows.append(row)
    return rows, raws


# A generated history: the ledger and the raw deciles by sensor, recipe and issue.
@dataclass(frozen=True)
class CausalSource:
    ledger: pd.DataFrame
    raw: dict

    # forecast() of one sensor and recipe. The stored input must be the one rebuilt now.
    def cell(self, sensor: str, recipe: str) -> Callable:
        rows = self.ledger[(self.ledger["sensor"] == sensor) & (self.ledger["recipe"] == recipe)].set_index("issue")

        def forecast(issue: pd.Timestamp, inputs: IssueInputs) -> tuple[np.ndarray, str]:
            if issue not in rows.index or rows.at[issue, "status"] not in ("ok", "fallback", "failed"):
                raise ValueError(f"NO STORED FORECAST for the eligible issue {issue} of {sensor}, {recipe}")
            if rows.at[issue, "input_sha256"] != inputs.digest:
                raise ValueError(f"INPUT OF {sensor}, {recipe} AT {issue} DIFFERS FROM THE GENERATED ONE")
            return self.raw[sensor, recipe, issue], rows.at[issue, "status"]
        return forecast


# Long table of generated forecasts, in a fixed order.
def forecast_table(raws: dict) -> pd.DataFrame:
    parts = []
    for (sensor, recipe, issue), raw in sorted(raws.items()):
        steps = np.arange(1, HORIZON + 1)
        parts.append(pd.DataFrame({"sensor": sensor, "recipe": recipe, "issue": issue, "step": steps,
                                   "target": issue + (steps - 1) * STEP,
                                   **{c: raw[:, j] for j, c in enumerate(QUANTILE_COLUMNS)}}))
    columns = ["sensor", "recipe", "issue", "step", "target", *QUANTILE_COLUMNS]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


# Reads generated forecasts back and checks that each one is complete and belongs to a ledger row that ran.
def read_causal(ledger_path: Path, forecasts_path: Path) -> CausalSource:
    ledger = pd.read_csv(ledger_path, parse_dates=["issue"], keep_default_na=False)
    if ledger.duplicated(["sensor", "recipe", "issue"]).any():
        raise ValueError("THE ISSUE LEDGER HAS DUPLICATES")
    rows = pd.read_csv(forecasts_path, parse_dates=["issue", "target"], float_precision="round_trip")
    raw = {}
    for key, part in rows.groupby(["sensor", "recipe", "issue"]):
        if (part["step"].tolist() != list(range(1, HORIZON + 1))
                or not (part["target"] == part["issue"] + (part["step"] - 1) * STEP).all()):
            raise ValueError(f"INCOMPLETE OR DUPLICATE STEPS for {key}")
        raw[key] = part[QUANTILE_COLUMNS].to_numpy(dtype=float)
    ran = ledger[ledger["status"].isin(["ok", "fallback", "failed"])]
    if set(raw) != set(ran[["sensor", "recipe", "issue"]].itertuples(index=False, name=None)):
        raise ValueError("THE FORECASTS DO NOT MATCH THE ISSUE LEDGER")
    return CausalSource(ledger, raw)
