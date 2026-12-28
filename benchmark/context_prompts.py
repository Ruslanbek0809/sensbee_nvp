# The prompts of the LLM context arm (Qwen3-14B, family F4c): plain text, no model.
# Arms: D0 is the dated 14-day history, D1 adds the sensor text and the forecast calendar, D2 adds the neighbours'
# last 24 hours (weather) or the recently occupied hours (hall), and a summary of the last 28 days.
# All arms share the same history and instruction text.
#
# The wording, the row formats and the rounding are fixed by the locked design. A change needs a new protocol entry.
#
# build_messages() is the one place that decides what a prompt sees:
# - the target series is cut at the origin and then forward-filled (tasks.context_window);
# - the neighbours are read only in the 24 hours before the origin, and never filled: an hour with a missing quarter
#   is NA. So they don't come from covariates.covariate_window, which fills them;
# - from the origin on, only the calendar is used.
# Times are Berlin times with their UTC offset, in UTC order. So the hour repeated in autumn appears twice and the
# hour skipped in spring never appears.

import numpy as np
import pandas as pd

from benchmark.covariates import berlin, calendar
from benchmark.snapshot import BUCKETS_PER_DAY
from benchmark.tasks import HORIZON, STEP, context_window

ARMS = ("D0", "D1", "D2")
HISTORY_DAYS = 14
SUMMARY_DAYS = 28
DATES_PER_SLOT = 4   # opening hours: the latest dates of a weekday that a clock slot is judged on
OCCUPIED_DATES = 2   # and how many of them need visitors
SYSTEM_TEXT = ("You forecast a regularly sampled time series. Use only the supplied information. "
               "Return numerical values only.")
INSTRUCTION = ("Forecast the next 96 consecutive 15-minute observations in chronological order. Return exactly 96 "
               "comma-separated numbers on one line. Do not include dates, units, labels or explanations.")
SENSOR_TEXT = {
    "STUTZERBACH_WEATHER_STATION": "Sensor: Stützerbach, Germany. Air temperature in degrees Celsius. Each value is a "
                                   "15-minute average.",
    "EISHALLE": "Sensor: Eishalle, Ilmenau, Germany. Visitors present. Each value is the maximum count in a 15-minute "
                "interval. Counts are nonnegative integers. The counter returns to zero when the facility closes.",
}
DECIMALS = {"STUTZERBACH_WEATHER_STATION": 1, "EISHALLE": 0}  # of the history values
NEIGHBOURS = {"STUTZERBACH_WEATHER_STATION": {"MANEBACH_WEATHER_STATION": "Manebach",
                                              "FRAUENWALD_WEATHER_STATION": "Frauenwald"},
              "EISHALLE": {}}
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


# A number with fixed decimals, rounded to nearest with ties to even, without a negative zero.
def _number(value: float, decimals: int) -> str:
    text = f"{value:.{decimals}f}"
    return text.lstrip("-") if float(text) == 0 else text


# "HH:MM ±HH:MM" of a Berlin time.
def _clock(local: pd.Timestamp) -> str:
    offset = local.strftime("%z")
    return f"{local:%H:%M} {offset[:3]}:{offset[3:]}"


# "YYYY-MM-DD Weekday HH:MM ±HH:MM" of a Berlin time. strftime's %A depends on the locale, so the name is looked up.
def _dated(local: pd.Timestamp) -> str:
    return f"{local:%Y-%m-%d} {WEEKDAYS[local.weekday()]} {_clock(local)}"


# The `days` days of the target before the origin, forward-filled. Raises unless they are consecutive buckets up to the
# origin. The order is checked before the cut and the filling, because a label slice of an unsorted series can hold
# later values.
def _history(series: pd.Series, origin: pd.Timestamp, days: int) -> pd.Series:
    if not series.index.is_monotonic_increasing:
        raise ValueError(f"INCOMPLETE HISTORY before {origin}: THE TARGET IS NOT IN TIME ORDER")
    history = context_window(series, origin, days * BUCKETS_PER_DAY)
    grid = pd.date_range(end=origin - STEP, periods=len(history), freq=STEP)
    if history.empty or not history.index.equals(grid):
        raise ValueError(f"INCOMPLETE HISTORY before {origin}")
    return history


# The history: 14 rows of 96 values, each labelled with its first bucket.
def history_rows(series: pd.Series, origin: pd.Timestamp, decimals: int) -> str:
    history = _history(series, origin, HISTORY_DAYS)
    if len(history) != HISTORY_DAYS * BUCKETS_PER_DAY:
        raise ValueError(f"INCOMPLETE HISTORY before {origin}")
    starts = berlin(history.index[::BUCKETS_PER_DAY])
    rows = history.to_numpy(dtype=float).reshape(HISTORY_DAYS, BUCKETS_PER_DAY)
    return "\n".join(f"{_dated(start)} | {','.join(_number(value, decimals) for value in row)}"
                     for start, row in zip(starts, rows))


# Block C: the forecast window as runs with one Berlin date and one offset, with their holiday flags. A run's end is
# exclusive and is the start of the next one.
def calendar_rows(origin: pd.Timestamp) -> str:
    index = pd.date_range(origin, periods=HORIZON + 1, freq=STEP)
    local = berlin(index)
    flags = calendar(index[:HORIZON])
    starts = [i for i in range(HORIZON)
              if i == 0 or (local[i].date(), local[i].utcoffset()) != (local[i - 1].date(), local[i - 1].utcoffset())]
    return " | ".join(f"{_dated(local[a])} to {local[b]:%Y-%m-%d} {_clock(local[b])} "
                      f"public={flags['public_holiday'].iloc[a]:.0f} school={flags['school_holiday'].iloc[a]:.0f}"
                      for a, b in zip(starts, [*starts[1:], HORIZON]))


# Block O: for each weekday of the forecast window, the clock times with visitors on at least OCCUPIED_DATES of the
# latest DATES_PER_SLOT dates in the last 28 days. A date counts once per slot, also where autumn repeats the slot.
# Returns the text and the number of dates found per weekday.
def opening(series: pd.Series, origin: pd.Timestamp) -> tuple[str, dict[str, int]]:
    history = _history(series, origin, SUMMARY_DAYS)
    local = berlin(history.index)
    slots = (local.hour * 4 + local.minute // 15).to_numpy()
    occupied = pd.Series(history.to_numpy() > 0).groupby([local.date, slots]).max().unstack()  # dates × slots
    rows, support = [], {}
    for weekday in dict.fromkeys(berlin(pd.date_range(origin, periods=HORIZON, freq=STEP)).weekday):
        name = WEEKDAYS[weekday]
        dates = occupied[[date.weekday() == weekday for date in occupied.index]]
        support[name] = len(dates)
        if len(dates) < OCCUPIED_DATES:
            rows.append(f"{name} NA")
            continue
        marked = [slot for slot in dates if dates[slot].dropna().iloc[-DATES_PER_SLOT:].sum() >= OCCUPIED_DATES]
        starts = [slot for slot in marked if slot - 1 not in marked]
        ends = [slot + 1 for slot in marked if slot + 1 not in marked]
        spans = [f"{a // 4:02d}:{a % 4 * 15:02d}-{b // 4:02d}:{b % 4 * 15:02d}" for a, b in zip(starts, ends)]
        rows.append(f"{name} {','.join(spans) or 'none'}")
    return " | ".join(rows), support


# Block N: hourly means of the neighbours' unfilled 15-min temperatures over the 24 hours before the origin.
def neighbour_rows(neighbours: dict[str, pd.Series], origin: pd.Timestamp) -> str:
    grid = pd.date_range(end=origin - STEP, periods=BUCKETS_PER_DAY, freq=STEP)
    names = NEIGHBOURS["STUTZERBACH_WEATHER_STATION"]
    hours = {label: neighbours[station].reindex(grid).to_numpy(dtype=float).reshape(-1, 4).mean(axis=1)
             for station, label in names.items()}  # NaN when a quarter is missing
    return " | ".join(
        f"{start:%Y-%m-%d} {_clock(start)} "
        + " ".join(f"{label}={'NA' if np.isnan(means[i]) else _number(means[i], 1)}" for label, means in hours.items())
        for i, start in enumerate(berlin(grid[::4])))


# Block H: minimum, maximum and median daily range of the last 28 days, NA unless all 28 blocks are there.
def history_summary(series: pd.Series, origin: pd.Timestamp) -> str:
    values = _history(series, origin, SUMMARY_DAYS).to_numpy(dtype=float)
    low = high = spread = "NA"
    if len(values) == SUMMARY_DAYS * BUCKETS_PER_DAY:
        blocks = values.reshape(SUMMARY_DAYS, BUCKETS_PER_DAY)
        low, high, spread = (_number(v, 1) for v in (values.min(), values.max(), np.median(np.ptp(blocks, axis=1))))
    return f"Previous 28 days: minimum {low}, maximum {high}, median daily range {spread}."


# The chat messages of one forecast.
# series: the target on its 15-min grid (tasks.target_series). neighbours: each neighbour's unfilled 15-min
# temperature by sensor name, read by D2 on the weather station only.
def build_messages(arm: str, sensor: str, origin: pd.Timestamp, series: pd.Series,
                   neighbours: dict[str, pd.Series]) -> list[dict[str, str]]:
    if arm not in ARMS or sensor not in SENSOR_TEXT:
        raise ValueError(f"NO CONTEXT PROMPT FOR ARM {arm} ON {sensor}")
    blocks = []
    if arm != "D0":
        blocks += [SENSOR_TEXT[sensor], f"Forecast calendar: {calendar_rows(origin)}"]
    if arm == "D2":
        blocks.append("Neighbouring hourly temperatures in degrees Celsius: " + neighbour_rows(neighbours, origin)
                      if NEIGHBOURS[sensor] else
                      "Recently occupied weekday intervals: " + opening(series, origin)[0])
        blocks.append(history_summary(series, origin))
    user = "\n".join([*blocks, "History", history_rows(series, origin, DECIMALS[sensor]), INSTRUCTION])
    return [{"role": "system", "content": SYSTEM_TEXT}, {"role": "user", "content": user}]
