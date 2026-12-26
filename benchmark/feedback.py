# Prediction bands that learn from their own misses.
#
# A band is widened around the median by a factor (benchmark/bands.py). The factors there are fixed. Here a factor
# follows the forecasts' own record: too many outcomes outside the 80 % band make it wider, too few narrower.
# Variants, one state each per sensor and recipe:
# - "raw": factor 1. "fixed": the recipe's frozen factor.
# - "online": c <- clip(c * exp(gamma * (m - 0.20)), 1, 3), with m the share of new outcomes outside their band.
# - "online-3": the same with one factor each for steps 1-4, 5-24 and 25-96.
# - "window": bands.fit_factor on the outcomes whose bucket starts in the last W days, or the frozen factor when
#   there are fewer than MIN_WINDOW_STEPS.
#
# advance() is one scheduled update. The caller names the time: nothing here reads a clock, a file, a network or a
# model, so the service can use the same functions. The rules it enforces:
# - an outcome counts only when its 15-min bucket has ended at the update time;
# - a miss is judged on the band that was served, never on the current factor;
# - an outcome is identified by its forecast's issue time and step. Two forecasts of one bucket are two outcomes;
# - an outcome counts once. A repeated delivery changes nothing, and one with another value is refused.
# Which outcomes are eligible (observed, hall open) is the caller's part, with counted().
#
# All times are naive UTC. Step j of a forecast issued at o is the bucket that starts at o + (j - 1) * 15 min.

import hashlib
import math
import struct
from bisect import bisect_left
from dataclasses import dataclass, field, replace
from typing import Iterable, NamedTuple, Optional

import numpy as np
import pandas as pd

from benchmark.bands import BAND_FACTORS, FIT_GRID, fit_factor, nonzero_bands, widen
from benchmark.tasks import HORIZON, QUANTILE_LEVELS, STEP

SCHEMA = 2
RECIPES = {"chronos2": BAND_FACTORS["plain"], "chronos2+stations": BAND_FACTORS["stations"],
           "mask0_chronos2_recent_t0.3": BAND_FACTORS["mask"]}
VARIANTS = ("raw", "fixed", "online", "online-3", "window")
TARGET_MISS = 0.20
LOWEST, HIGHEST = float(FIT_GRID[0]), float(FIT_GRID[-1])
WHOLE = (("1-96", 1, HORIZON),)
STEP_GROUPS = (("1-4", 1, 4), ("5-24", 5, 24), ("25-96", 25, HORIZON))
MIN_WINDOW_STEPS = 384
CARRY_GAP = pd.Timedelta("24h")


# One forecast step whose outcome is known: the outcome, the band served at the issue, and the raw deciles in rising
# order.
class Contribution(NamedTuple):
    issue: pd.Timestamp
    step: int
    y: float
    low: float
    high: float
    deciles: tuple[float, ...]

    @property
    def target(self) -> pd.Timestamp:
        return self.issue + (self.step - 1) * STEP


# The state of one variant for one sensor and recipe.
# - factors: one factor, or three for "online-3".
# - consumed: a digest of the complete contribution, by (issue, step).
# - history: the contributions inside the rolling window ("window" only), by target, issue and step.
@dataclass(frozen=True)
class State:
    recipe: str
    variant: str
    setting: Optional[float]
    start: float
    season: str
    factors: tuple[float, ...]
    clock: Optional[pd.Timestamp] = None
    consumed: dict = field(default_factory=dict)
    history: tuple[Contribution, ...] = ()


# The step groups of a variant, one per factor.
def groups(variant: str) -> tuple[tuple[str, int, int], ...]:
    return STEP_GROUPS if variant == "online-3" else WHOLE


# A state without any feedback. setting: gamma for the online variants, the days W for "window".
# start replaces the recipe's frozen factor. season names a hall's season (continue_state).
def initial_state(recipe: str, variant: str, setting: Optional[float] = None, *, start: Optional[float] = None,
                  season: str = "") -> State:
    if variant not in VARIANTS or (setting is None) != (variant in ("raw", "fixed")):
        raise ValueError(f"UNKNOWN VARIANT OR SETTING: {variant}, {setting}")
    if setting is not None and not (setting >= 0 and math.isfinite(setting)):
        raise ValueError(f"INVALID SETTING {setting}")
    if start is None:
        if recipe not in RECIPES:
            raise ValueError(f"NO FROZEN FACTOR for {recipe}")
        start = RECIPES[recipe]
    if variant == "raw":
        start = 1.0
    if not LOWEST <= start <= HIGHEST:
        raise ValueError(f"START FACTOR {start} OUTSIDE [{LOWEST}, {HIGHEST}]")
    return State(recipe, variant, setting, start, season, (start,) * len(groups(variant)))


# True when the bucket of a forecast step has ended at `now`.
def completed(issue: pd.Timestamp, step: int, now: pd.Timestamp) -> bool:
    return issue + step * STEP <= now


# Only halls require an independently open step and a nonzero served band.
def counted(raw: np.ndarray, open_steps: np.ndarray, *, hall: bool = True) -> np.ndarray:
    if not hall:
        return np.ones(len(raw), dtype=bool)
    return np.asarray(open_steps, dtype=bool) & nonzero_bands(np.asarray(raw, dtype=float))


# Raw deciles [steps, levels] of one forecast, widened by one factor or by one per step group.
def widen_steps(raw: np.ndarray, levels: tuple[float, ...], factors: tuple[float, ...]) -> np.ndarray:
    if len(factors) == 1:
        return widen(raw, levels, factors[0])
    return np.concatenate([widen(raw[first - 1:last], levels, factor)
                           for (_, first, last), factor in zip(STEP_GROUPS, factors)])


# The deciles a state serves for a new forecast.
def apply_bands(raw: np.ndarray, levels: tuple[float, ...], state: State) -> np.ndarray:
    return widen_steps(raw, levels, state.factors)


# The order of contributions: by target, issue and step.
def _order(c: Contribution) -> tuple:
    return c.target, c.issue, c.step


# The key already binds issue and step. Retain the remaining fields without copying whole forecast histories.
def _digest(c: Contribution) -> str:
    return hashlib.sha256(struct.pack(">12d", c.y, c.low, c.high, *c.deciles)).hexdigest()


# The new contributions of a delivery, by target, issue and step. Refuses an outcome that can't be known yet, has no
# value, or contradicts one that was already delivered.
def _fresh(state: State, now: pd.Timestamp, contributions: Iterable[Contribution]) -> list[Contribution]:
    fresh: dict = {}
    for c in contributions:
        key = (c.issue, c.step)
        if not completed(c.issue, c.step, now):
            raise ValueError(f"BUCKET NOT COMPLETE at {now}: step {c.step} of {c.issue}")
        if not math.isfinite(c.y):
            raise ValueError(f"NO OUTCOME for step {c.step} of {c.issue}")
        if key in state.consumed:
            if state.consumed[key] != _digest(c):
                raise ValueError(f"CONFLICTING OUTCOMES for step {c.step} of {c.issue}")
        elif fresh.setdefault(key, c) != c:
            raise ValueError(f"CONFLICTING OUTCOMES for step {c.step} of {c.issue}")
    return sorted(fresh.values(), key=_order)


# The rolling history from the oldest allowed bucket on, with the new contributions. Both parts are in order already,
# so only a late outcome makes it sort again.
def _rolled(history: tuple[Contribution, ...], fresh: list[Contribution],
            oldest: pd.Timestamp) -> tuple[Contribution, ...]:
    kept = history[bisect_left(history, oldest, key=lambda c: c.target):]
    added = tuple(fresh[bisect_left(fresh, oldest, key=lambda c: c.target):])
    if kept and added and _order(added[0]) < _order(kept[-1]):
        return tuple(sorted(kept + added, key=_order))
    return kept + added


# bands.fit_factor on the rolling history. It reads the median and the two band limits only, so it gets those three
# columns: the same factor as with all nine, in less than half the time.
def _window_factor(history: tuple[Contribution, ...]) -> float:
    kept = (0.1, 0.5, 0.9)
    low, median, high = (QUANTILE_LEVELS.index(level) for level in kept)
    rows = [(c.deciles[low], c.deciles[median], c.deciles[high]) for c in history]
    return fit_factor(np.array([c.y for c in history]), np.array(rows), kept)[0]


# One scheduled update at issue_time. Returns the new state and one audit row per factor:
# - prior and new factor, the new outcomes and misses, and whether the factor sits at a bound;
# - basis: the outcomes the factor rests on (the rolling history for "window", else the new ones).
# Repeating the last update with the same outcomes returns the state unchanged and no rows.
def advance(state: State, issue_time: pd.Timestamp,
            contributions: Iterable[Contribution], *,
            unavailable: tuple[tuple[pd.Timestamp, pd.Timestamp], ...] = ()) -> tuple[State, list[dict]]:
    now = pd.Timestamp(issue_time)
    if state.clock is not None and now < state.clock:
        raise ValueError(f"UPDATE AT {now} IS BEFORE THE LAST ONE AT {state.clock}")
    fresh = _fresh(state, now, contributions)
    if now == state.clock:
        if fresh:
            raise ValueError(f"UPDATE AT {now} IS ALREADY COMMITTED")
        return state, []
    history = state.history
    if state.variant == "window":
        # Weather zero bands count online, but never towards the fit minimum. Keep the underlying history
        # while an outage's end is provisional. A later report may narrow the interval for subsequent fits.
        usable = [c for c in fresh if c.deciles[0] != 0 or c.deciles[-1] != 0]
        history = _rolled(history, usable, now - pd.Timedelta(days=state.setting))
        fit = history
        if unavailable:
            fit = tuple(c for c in history if not any(start <= c.target < end for start, end in unavailable))
    factors, rows = [], []
    for (name, first, last), prior in zip(groups(state.variant), state.factors):
        own = [c for c in fresh if first <= c.step <= last]
        misses = sum(not c.low <= c.y <= c.high for c in own)
        factor, basis = prior, len(own)
        if state.variant in ("online", "online-3") and own:
            moved = prior * math.exp(state.setting * (misses / len(own) - TARGET_MISS))
            factor = min(max(moved, LOWEST), HIGHEST)
        elif state.variant == "window":
            factor, basis = state.start, len(fit)
            if basis >= MIN_WINDOW_STEPS:
                factor = _window_factor(fit)
        factors.append(factor)
        rows.append({"group": name, "prior": prior, "resolved": len(own), "misses": misses, "basis": basis,
                     "factor": factor, "at_bound": factor in (LOWEST, HIGHEST)})
    consumed = {**state.consumed, **{(c.issue, c.step): _digest(c) for c in fresh}}
    return replace(state, factors=tuple(factors), clock=now, consumed=consumed, history=history), rows


# True when a window that starts at next_start continues the one that ended at previous_end: the same season (always
# for weather) and a gap of at most 24 hours.
def carries(previous_end: pd.Timestamp, next_start: pd.Timestamp, season: str, next_season: str) -> bool:
    if next_start < previous_end:
        raise ValueError(f"WINDOW STARTS BEFORE THE PREVIOUS END: {next_start}, {previous_end}")
    return season == next_season and next_start - previous_end <= CARRY_GAP


# The state at the start of the next window: unchanged when it carries over, else without any feedback.
def continue_state(state: State, previous_end: pd.Timestamp, next_start: pd.Timestamp, season: str) -> State:
    if carries(previous_end, next_start, state.season, season):
        return state
    return initial_state(state.recipe, state.variant, state.setting, start=state.start, season=season)


# A state as plain JSON values. Floats keep every digit, and equal states give equal records.
def encode_state(state: State) -> dict:
    consumed: dict = {}
    for (issue, step), digest in sorted(state.consumed.items()):
        consumed.setdefault(issue.isoformat(), []).append([step, digest])
    return {"schema": SCHEMA, "recipe": state.recipe, "variant": state.variant, "setting": state.setting,
            "start": state.start, "season": state.season, "factors": list(state.factors),
            "clock": None if state.clock is None else state.clock.isoformat(), "consumed": consumed,
            "history": [[c.issue.isoformat(), *c[1:5], list(c.deciles)] for c in state.history]}


# The state of an encode_state() record. Refuses another schema and anything that isn't a possible state.
def decode_state(record: dict) -> State:
    fields = {"schema", "recipe", "variant", "setting", "start", "season", "factors", "clock", "consumed", "history"}
    if set(record) != fields or record["schema"] != SCHEMA:
        raise ValueError(f"NOT A FEEDBACK STATE OF SCHEMA {SCHEMA}")
    empty = initial_state(record["recipe"], record["variant"], record["setting"], start=record["start"],
                          season=record["season"])
    factors = tuple(record["factors"])
    if len(factors) != len(empty.factors) or not all(LOWEST <= f <= HIGHEST for f in factors):
        raise ValueError(f"INVALID FACTORS {factors}")
    return replace(empty, factors=factors, clock=None if record["clock"] is None else pd.Timestamp(record["clock"]),
                   consumed={(pd.Timestamp(issue), step): digest for issue, steps in record["consumed"].items()
                             for step, digest in steps},
                   history=tuple(Contribution(pd.Timestamp(issue), *rest, tuple(deciles))
                                 for issue, *rest, deciles in record["history"]))
