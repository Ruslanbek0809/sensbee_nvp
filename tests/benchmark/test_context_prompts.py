# Tests for the Qwen context prompts (benchmark/context_prompts.py). The expected texts are written out here from
# hand-chosen values, never taken from the builder:
# - the complete user message of both sensors and all three arms
# - calendar, history, neighbour and opening rows across both clock changes
# - the occupancy rule: two dates, four dates per slot, repeated autumn slots, none and NA
# - unavailable neighbour hours and history summaries
# - no value at or after the origin reaches a prompt

import numpy as np
import pandas as pd
import pytest

from benchmark import context_prompts as cp
from benchmark.tasks import TASKS

WEATHER, HALL = "STUTZERBACH_WEATHER_STATION", "EISHALLE"
MANEBACH, FRAUENWALD = "MANEBACH_WEATHER_STATION", "FRAUENWALD_WEATHER_STATION"
STEP = pd.Timedelta("15min")
SYSTEM = ("You forecast a regularly sampled time series. Use only the supplied information. "
          "Return numerical values only.")
ASK = ("Forecast the next 96 consecutive 15-minute observations in chronological order. Return exactly 96 "
       "comma-separated numbers on one line. Do not include dates, units, labels or explanations.")


# A constant series on the 15-min grid of [start, end).
def _flat(start: str, end: str, value: float = 0.0) -> pd.Series:
    return pd.Series(value, index=pd.date_range(start, end, freq=STEP, inclusive="left"))


# Sets a Berlin-local span [start, end) of a series to a value.
def _fill(series: pd.Series, start: str, end: str, value: float) -> None:
    local = series.index.tz_localize("UTC").tz_convert("Europe/Berlin")
    series[(local >= pd.Timestamp(start, tz="Europe/Berlin")) & (local < pd.Timestamp(end, tz="Europe/Berlin"))] = value


# Stützerbach at 2026-02-16 00:00 UTC, the first day of a school holiday. Block d of the 28 days before the origin
# holds d - 20 and ends 3 higher (5 higher from block 20 on), so the median daily range is 3 and the mean is not.
# Block 20 holds -0.04. The days before the 28 and the values from the origin on are far outside.
def _weather() -> tuple[pd.Timestamp, pd.Series, dict[str, pd.Series]]:
    origin = pd.Timestamp("2026-02-16")
    series = _flat("2026-01-10", "2026-02-20", 99.0)
    for d in range(28):
        start = origin - (28 - d) * pd.Timedelta("1D")
        series[start: start + 95 * STEP] = -0.04 if d == 20 else d - 20
        series[start + 95 * STEP] = d - 20 + (3 if d < 20 else 5)
    manebach, frauenwald = _flat("2026-02-10", "2026-02-20", 77.0), _flat("2026-02-10", "2026-02-20", 1.0)
    for hour in range(24):  # quarters h, h, h + 1, h + 1: mean h + 0.5
        start = pd.Timestamp("2026-02-15") + hour * pd.Timedelta("1h")
        manebach[start: start + 3 * STEP] = [hour, hour, hour + 1, hour + 1]
    frauenwald = frauenwald.drop(pd.Timestamp("2026-02-15 05:30"))
    return origin, series, {MANEBACH: manebach, FRAUENWALD: frauenwald}


# Eishalle at 2026-02-16 06:00 UTC (Monday 07:00). Mondays 10-12 and 20-24 have visitors on two dates, Monday 14-15
# and Tuesday 9-10 on one.
def _hall() -> tuple[pd.Timestamp, pd.Series, dict[str, pd.Series]]:
    series = _flat("2026-01-10", "2026-02-20")
    for start, end, value in (("2026-01-12 10:00", "2026-01-12 18:00", 90), ("2026-01-19 20:00", "2026-01-20", 40),
                              ("2026-01-26 14:00", "2026-01-26 15:00", 3), ("2026-02-02 10:00", "2026-02-02 12:00", 5),
                              ("2026-02-02 20:00", "2026-02-03", 7), ("2026-02-03 09:00", "2026-02-03 10:00", 2),
                              ("2026-02-09 10:00", "2026-02-09 12:00", 5), ("2026-02-16 07:00", "2026-02-20", 80)):
        _fill(series, start, end, value)
    return pd.Timestamp("2026-02-16 06:00"), series, {}


WEATHER_DAYS = [(2, "Monday"), (3, "Tuesday"), (4, "Wednesday"), (5, "Thursday"), (6, "Friday"), (7, "Saturday"),
                (8, "Sunday"), (9, "Monday"), (10, "Tuesday"), (11, "Wednesday"), (12, "Thursday"), (13, "Friday"),
                (14, "Saturday"), (15, "Sunday")]
WEATHER_VALUES = [("-6.0", "-3.0"), ("-5.0", "-2.0"), ("-4.0", "-1.0"), ("-3.0", "0.0"), ("-2.0", "1.0"),
                  ("-1.0", "2.0"), ("0.0", "5.0"), ("1.0", "6.0"), ("2.0", "7.0"), ("3.0", "8.0"), ("4.0", "9.0"),
                  ("5.0", "10.0"), ("6.0", "11.0"), ("7.0", "12.0")]
WEATHER_HISTORY = "\n".join(
    f"2026-02-{day:02d} {name} 01:00 +01:00 | " + ",".join([value] * 95 + [last])
    for (day, name), (value, last) in zip(WEATHER_DAYS, WEATHER_VALUES))
WEATHER_D1 = (
    "Sensor: Stützerbach, Germany. Air temperature in degrees Celsius. Each value is a 15-minute average.\n"
    "Forecast calendar: 2026-02-16 Monday 01:00 +01:00 to 2026-02-17 00:00 +01:00 public=0 school=1 | "
    "2026-02-17 Tuesday 00:00 +01:00 to 2026-02-17 01:00 +01:00 public=0 school=1\n")
NEIGHBOUR_ROWS = [f"2026-02-15 {hour + 1:02d}:00 +01:00 Manebach={hour}.5 Frauenwald={'NA' if hour == 5 else '1.0'}"
                  for hour in range(23)] + ["2026-02-16 00:00 +01:00 Manebach=23.5 Frauenwald=1.0"]
WEATHER_D2 = (WEATHER_D1 + "Neighbouring hourly temperatures in degrees Celsius: " + " | ".join(NEIGHBOUR_ROWS)
              + "\nPrevious 28 days: minimum -20.0, maximum 12.0, median daily range 3.0.\n")

ZEROS = ["0"] * 96
HALL_ROWS = {2: ["0"] * 12 + ["5"] * 8 + ["0"] * 32 + ["7"] * 16 + ["0"] * 28,   # Monday 07:00 on: 10-12, 20-24
             3: ["0"] * 8 + ["2"] * 4 + ["0"] * 84,                             # Tuesday 9-10
             9: ["0"] * 12 + ["5"] * 8 + ["0"] * 76}
HALL_HISTORY = "\n".join(f"2026-02-{day:02d} {name} 07:00 +01:00 | " + ",".join(HALL_ROWS.get(day, ZEROS))
                         for day, name in WEATHER_DAYS)
HALL_D1 = (
    "Sensor: Eishalle, Ilmenau, Germany. Visitors present. Each value is the maximum count in a 15-minute interval. "
    "Counts are nonnegative integers. The counter returns to zero when the facility closes.\n"
    "Forecast calendar: 2026-02-16 Monday 07:00 +01:00 to 2026-02-17 00:00 +01:00 public=0 school=1 | "
    "2026-02-17 Tuesday 00:00 +01:00 to 2026-02-17 07:00 +01:00 public=0 school=1\n")
HALL_D2 = (HALL_D1 + "Recently occupied weekday intervals: Monday 10:00-12:00,20:00-24:00 | Tuesday none\n"
           "Previous 28 days: minimum 0.0, maximum 40.0, median daily range 0.0.\n")
CASES = [(WEATHER, _weather, WEATHER_HISTORY, {"D0": "", "D1": WEATHER_D1, "D2": WEATHER_D2}),
         (HALL, _hall, HALL_HISTORY, {"D0": "", "D1": HALL_D1, "D2": HALL_D2})]


@pytest.mark.parametrize("arm", ["D0", "D1", "D2"])
@pytest.mark.parametrize("sensor,data,history,blocks", CASES, ids=["weather", "hall"])
def test_the_complete_message_of_every_sensor_and_arm(sensor, data, history, blocks, arm):
    origin, series, neighbours = data()
    messages = cp.build_messages(arm, sensor, origin, series, neighbours)
    assert [m["role"] for m in messages] == ["system", "user"] and messages[0]["content"] == SYSTEM
    assert messages[1]["content"] == f"{blocks[arm]}History\n{history}\n{ASK}"


# Autumn: 02:00 comes twice and is told apart by its offset. Spring: a run ends at 03:00, never at the skipped 02:00.
@pytest.mark.parametrize("origin,rows", [
    ("2025-10-26 00:00", "2025-10-26 Sunday 02:00 +02:00 to 2025-10-26 02:00 +01:00 public=0 school=0 | "
                         "2025-10-26 Sunday 02:00 +01:00 to 2025-10-27 00:00 +01:00 public=0 school=0 | "
                         "2025-10-27 Monday 00:00 +01:00 to 2025-10-27 01:00 +01:00 public=0 school=0"),
    ("2026-03-29 00:00", "2026-03-29 Sunday 01:00 +01:00 to 2026-03-29 03:00 +02:00 public=0 school=0 | "
                         "2026-03-29 Sunday 03:00 +02:00 to 2026-03-30 00:00 +02:00 public=0 school=0 | "
                         "2026-03-30 Monday 00:00 +02:00 to 2026-03-30 02:00 +02:00 public=0 school=0"),
    ("2026-04-02 18:00", "2026-04-02 Thursday 20:00 +02:00 to 2026-04-03 00:00 +02:00 public=0 school=0 | "
                         "2026-04-03 Friday 00:00 +02:00 to 2026-04-03 20:00 +02:00 public=1 school=0"),
])
def test_calendar_rows_split_at_midnight_and_at_the_clock_change(origin, rows):
    assert cp.calendar_rows(pd.Timestamp(origin)) == rows


def test_history_labels_and_neighbour_hours_follow_the_clock_change():
    origin = pd.Timestamp("2025-10-28 00:00")
    history = cp.history_rows(_flat("2025-09-20", "2025-10-28", 4.0), origin, 1)
    labels = [row.split(" | ")[0] for row in history.split("\n")]
    assert len(labels) == 14
    assert labels[-3:] == ["2025-10-25 Saturday 02:00 +02:00", "2025-10-26 Sunday 02:00 +02:00",
                           "2025-10-27 Monday 01:00 +01:00"]
    neighbour = _flat("2025-10-25", "2025-10-28", 4.0)
    neighbour["2025-10-26 01:00": "2025-10-26 01:45"] = 6.0
    origin = pd.Timestamp("2025-10-27 00:00")
    rows = cp.neighbour_rows({MANEBACH: neighbour, FRAUENWALD: neighbour}, origin).split(" | ")
    assert len(rows) == 24 and rows[:2] == ["2025-10-26 02:00 +02:00 Manebach=4.0 Frauenwald=4.0",
                                            "2025-10-26 02:00 +01:00 Manebach=6.0 Frauenwald=6.0"]


# Both 02:00 quarters of 26 October are one date, so one more Sunday is needed.
def test_a_repeated_autumn_slot_counts_once():
    origin, series = pd.Timestamp("2025-11-01 18:00"), _flat("2025-09-20", "2025-11-02")
    series[pd.Timestamp("2025-10-26 00:00")] = series[pd.Timestamp("2025-10-26 01:00")] = 5
    assert cp.opening(series, origin)[0] == "Saturday none | Sunday none"
    _fill(series, "2025-10-19 02:00", "2025-10-19 02:15", 5)
    assert cp.opening(series, origin)[0] == "Saturday none | Sunday 02:00-02:15"


# After the spring change 28 days hold five Sundays with a 07:00 slot. Only the latest four count.
def test_only_the_latest_four_dates_of_a_slot_count():
    origin, series = pd.Timestamp("2026-04-12 06:00"), _flat("2026-03-01", "2026-04-13")
    _fill(series, "2026-03-15 07:00", "2026-03-15 08:00", 5)
    _fill(series, "2026-03-22 07:00", "2026-03-22 08:00", 5)
    text, dates = cp.opening(series, origin)
    assert text == "Sunday none | Monday none" and dates == {"Sunday": 5, "Monday": 4}
    _fill(series, "2026-04-05 07:00", "2026-04-05 07:30", 5)
    assert cp.opening(series, origin)[0] == "Sunday 07:00-07:30 | Monday none"


# Eight days hold two Mondays and one Tuesday. A summary needs all 28 blocks. A prompt needs its full history.
def test_missing_history_is_na_or_refused():
    origin, series = pd.Timestamp("2026-02-16 06:00"), _flat("2026-02-09", "2026-02-17")
    assert cp.opening(series, origin)[0] == "Monday none | Tuesday NA"
    na = "Previous 28 days: minimum NA, maximum NA, median daily range NA."
    assert cp.history_summary(_flat("2026-01-19 06:15", "2026-02-17", 3.0), origin) == na
    assert cp.history_summary(_flat("2026-01-19 06:00", "2026-02-17", 3.0), origin) != na
    for short in (series, _flat("2026-01-01", "2026-02-16 05:45")):
        with pytest.raises(ValueError, match="INCOMPLETE HISTORY"):
            cp.build_messages("D0", HALL, origin, short, {})


# A value stamped at the origin but placed before the last bucket would slip through a label slice. A repeated or a
# left-out bucket shifts the rows. Placed right before an empty first bucket, the later value fills it and is then cut
# away itself. Every block that reads the target refuses such a series.
@pytest.mark.parametrize("order", ["unsorted", "repeated", "left out", "before the history", "before the summary"])
def test_a_target_off_the_regular_grid_is_refused(order):
    origin, series, _ = _hall()
    past = series[series.index < origin]

    def fills(steps: int) -> pd.Series:
        first = past.index.get_loc(origin - steps * STEP)
        return pd.concat([past.iloc[:first], pd.Series({origin: 12345.0, past.index[first]: np.nan}),
                          past.iloc[first + 1:]])
    series = {"unsorted": pd.concat([past.iloc[:-1], pd.Series({origin: 12345.0}), past.iloc[-1:]]),
              "repeated": pd.concat([past.iloc[:-9], past.iloc[-10:]]),
              "left out": past.drop(past.index[-9]),
              "before the history": fills(1344), "before the summary": fills(2688)}[order]
    for block in (lambda: cp.build_messages("D0", HALL, origin, series, {}), lambda: cp.opening(series, origin),
                  lambda: cp.history_summary(series, origin)):
        with pytest.raises(ValueError, match="INCOMPLETE HISTORY"):
            block()


# A weather gap before the origin takes the last value before it, as in every model's context.
def test_a_weather_gap_in_the_history_is_filled_forward():
    origin, series, neighbours = _weather()
    series[pd.Timestamp("2026-02-15 10:00")] = np.nan
    assert cp.build_messages("D2", WEATHER, origin, series, neighbours) == cp.build_messages("D2", WEATHER, *_weather())


# Every value from the origin on is changed, blanked or cut off, in the target and in the neighbours: the same prompt.
# The last quarter before the origin does reach it.
@pytest.mark.parametrize("arm", ["D0", "D1", "D2"])
@pytest.mark.parametrize("sensor,data", [(WEATHER, _weather), (HALL, _hall)], ids=["weather", "hall"])
def test_nothing_from_the_origin_on_reaches_the_prompt(sensor, data, arm):
    origin, series, neighbours = data()
    reference = cp.build_messages(arm, sensor, origin, series, neighbours)

    def changed(edit) -> list[dict]:
        return cp.build_messages(arm, sensor, origin, edit(series), {k: edit(v) for k, v in neighbours.items()})

    future = {"raised": lambda s: s.where(s.index < origin, s + 100), "blank": lambda s: s.where(s.index < origin),
              "cut": lambda s: s[s.index < origin]}
    assert {name: changed(edit) == reference for name, edit in future.items()} == dict.fromkeys(future, True)
    last = origin - STEP
    assert cp.build_messages(arm, sensor, origin, series.where(series.index != last, 30), neighbours) != reference
    if neighbours:
        moved = {k: v.where(v.index != last, 30) for k, v in neighbours.items()}
        assert (cp.build_messages(arm, sensor, origin, series, moved) != reference) == (arm == "D2")


def test_unknown_arms_and_sensors_are_refused():
    origin, series, _ = _hall()
    for arm, sensor in (("E", HALL), ("D0", "SCHWIMMHALLE")):
        with pytest.raises(ValueError, match="NO CONTEXT PROMPT"):
            cp.build_messages(arm, sensor, origin, series, {})
    assert set(cp.SENSOR_TEXT) <= set(TASKS)
