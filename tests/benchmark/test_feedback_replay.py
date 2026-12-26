# Tests for benchmark/feedback_replay.py: what an issue may see, when an outcome arrives, restarts, and the checks on
# stored runs. The data are synthetic (conftest.py: feedback_world) and go through the real snapshot loader and runner.

import dataclasses
import hashlib
import json
import os
import shutil
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from benchmark import covariates as cov, feedback_replay as fr, tasks
from benchmark.snapshot import load_snapshot, sha256_file

HOURS, STEP = pd.Timedelta("1h"), tasks.STEP
ARMS = ["fixed", "online:0.2", "online-3:0.2", "window:7"]
STATIONS, MASK = fr.STATIONS, fr.MASK


# The known outages of the synthetic hall as an Availability.
def facts(world) -> fr.Availability:
    return fr.load_availability(world.availability, "sensbee-2026-04-28")


# A Feed of the world's data, optionally after changing its raw rows.
def feed(world, sensor: str, recipe: str = "chronos2", change=None) -> fr.Feed:
    frames = load_snapshot(world.snapshot)
    if change is not None:
        change(frames)
    return fr.Feed(frames, sensor, world.roster[sensor], recipe)


# The causal replay of one sensor and recipe with the model double, from a fresh or given position.
def causal_replay(world, sensor: str, recipe: str, start: str, end: str, change=None, availability=None,
                  position=None, arms=ARMS, after=None) -> tuple[fr.Position, fr.Log]:
    own = feed(world, sensor, recipe, change)
    model = world.mask if recipe == MASK else world.double

    def forecast(issue, inputs):
        window = {} if inputs.covariates is None else {"covariates": [inputs.covariates]}
        return model([inputs.context], tasks.HORIZON, tasks.QUANTILE_LEVELS, 0, **window)[0][0], "ok"

    start, end = pd.Timestamp(start), pd.Timestamp(end)
    position = position or fr.start_position({"sensor": sensor}, recipe, arms, fr.season_of(own.task.kind, start))
    decide, observe = fr.causal(own, recipe, availability or facts(world))
    return fr.replay(position, start, end, decide, observe, forecast, after)


# A short fingerprint of log rows or positions. Comparing the full text would make a failing test print megabytes.
def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, default=str).encode()).hexdigest()


# {issue: reason} of a log.
def reasons(log: fr.Log) -> dict[pd.Timestamp, str]:
    return {row["issue"]: row["reason"] for row in log.issues}


# Removes the raw rows of [start, end).
def without(frame: pd.DataFrame, start, end) -> pd.DataFrame:
    return frame[~((frame["created_at"] >= pd.Timestamp(start)) & (frame["created_at"] < pd.Timestamp(end)))]


# --- Issue times and inputs

def test_the_schedule_reaches_the_last_time_before_the_end():
    issues = fr.scheduled_issues(pd.Timestamp("2026-03-01"), pd.Timestamp("2026-03-29"))
    assert len(issues) == 112 and issues[-1] == pd.Timestamp("2026-03-28 18:00")
    assert fr.scheduled_issues(pd.Timestamp("2026-03-01 01:00"), pd.Timestamp("2026-03-01 12:00")).tolist() == [
        pd.Timestamp("2026-03-01 06:00")]


# At every origin the harness finds valid, the causal inputs are bit for bit the harness's own: context, covariate
# window and columns. The causal path builds them from the past alone.
@pytest.mark.parametrize("sensor, recipe", [("AAA_STATION", "chronos2"), ("AAA_STATION", STATIONS), ("HALL", MASK)])
def test_causal_inputs_equal_the_harness_inputs(feedback_world, sensor, recipe):
    frames, task = load_snapshot(feedback_world.snapshot), feedback_world.roster[sensor]
    series = tasks.target_series(frames[sensor], task)
    own = fr.Feed(frames, sensor, task, recipe)
    start, end = tasks.period_bounds(task, "test")
    table = tasks.origin_table(series, task, "test")
    origins = table.loc[table["valid"], "origin"]
    assert len(origins) > 90
    if recipe == STATIONS:
        frame, kinds, _ = cov.build("stations", sensor, frames, series, task, start, None, tasks.set_stations("october"))
    for origin in origins[::7]:
        inputs = fr.issue_inputs(own.before(origin), origin, recipe, facts(feedback_world).known(sensor, origin))
        context = tasks.context_window(series, origin, 28 * 96)
        assert inputs.reason == "ok" and inputs.context.equals(context) and len(context) == 2688
        if recipe == STATIONS:
            window = cov.covariate_window(frame, kinds, origin, context.index)
            pd.testing.assert_frame_equal(inputs.covariates, window, check_exact=True, check_freq=False)
            assert inputs.covariates.attrs["future_columns"] == window.attrs["future_columns"]


# AAA misses 03:00-05:00 on 12 March. The benchmark drops the four issues whose next 24 hours hold the gap. The causal
# history issues them and skips only the four that have it behind them.
def test_only_a_gap_in_the_past_prevents_an_issue(feedback_world):
    _, log = causal_replay(feedback_world, "AAA_STATION", "chronos2", "2026-03-10", "2026-03-15")
    seen = {time for time, reason in reasons(log).items() if reason == "recent_gap"}
    assert seen == set(pd.date_range("2026-03-12 06:00", "2026-03-13 00:00", freq="6h"))
    assert set(reasons(log).values()) == {"ok", "recent_gap"}
    series = tasks.target_series(load_snapshot(feedback_world.snapshot)["AAA_STATION"],
                                 feedback_world.roster["AAA_STATION"])
    table = tasks.origin_table(series, feedback_world.roster["AAA_STATION"], "validation").set_index("origin")["reason"]
    for time in pd.date_range("2026-03-11 06:00", "2026-03-12 00:00", freq="6h"):
        assert table[time] == "target_gap" and reasons(log)[time] == "ok"


# The record ends with the period, on 28 April. The last three issues have no complete day ahead and are issued.
def test_the_last_times_of_a_period_are_issued(feedback_world):
    _, log = causal_replay(feedback_world, "BBB_STATION", STATIONS, "2026-04-26", "2026-04-28")
    assert reasons(log) == {t: "ok" for t in pd.date_range("2026-04-26", "2026-04-27 18:00", freq="6h")}


# 28 days need 90 % observed: 3 of 28 days missing is too much, 2.5 is not. The gap lies before the last 14 days, so
# only the 28-day share decides.
@pytest.mark.parametrize("days, reason", [(3.0, "low_coverage"), (2.5, "ok")])
def test_the_past_context_needs_90_percent(feedback_world, days, reason):
    issue = pd.Timestamp("2026-03-20")
    hole = (issue - pd.Timedelta(days=15 + days), issue - pd.Timedelta(days=15))

    def change(frames):
        frames["BBB_STATION"] = without(frames["BBB_STATION"], *hole)

    own = feed(feedback_world, "BBB_STATION", change=change)
    assert fr.issue_inputs(own.before(issue), issue, "chronos2", []).reason == reason


def test_a_short_record_is_not_enough(feedback_world):
    own = feed(feedback_world, "AAA_STATION")
    issue = pd.Timestamp("2026-01-29")
    assert fr.issue_inputs(own.before(issue), issue, "chronos2", []).reason == "ok"
    assert fr.issue_inputs(own.before(issue - 6 * HOURS), issue - 6 * HOURS, "chronos2", []).reason == "short_history"


# The neighbour's future is blank although the snapshot has it. Its missing past keeps the last value.
def test_a_neighbour_is_seen_only_up_to_the_issue_time(feedback_world):
    issue = pd.Timestamp("2026-04-08 12:00")
    inputs = fr.issue_inputs(feed(feedback_world, "BBB_STATION", STATIONS).before(issue), issue, STATIONS, [])
    column = inputs.covariates["temperature_AAA_STATION"]
    assert column.loc[issue:].isna().all() and len(column.loc[issue:]) == 96
    assert column.loc["2026-04-08 03:00":"2026-04-08 04:45"].nunique() == 1
    assert inputs.covariates["solar_elevation"].notna().all()


def test_an_input_that_reaches_the_issue_time_is_refused(feedback_world):
    issue = pd.Timestamp("2026-03-20")
    later = feed(feedback_world, "AAA_STATION").before(issue + STEP)
    with pytest.raises(ValueError, match="REACHES THE ISSUE"):
        fr.issue_inputs(later, issue, "chronos2", [])


# --- Halls and outages

# A hall record from 1 July 2026 with 16 nonzero buckets on each open day, and a stray full day long before.
def hall_feed(open_dates, until: str = "2026-12-20", buckets: int = 16) -> fr.Feed:
    times = pd.date_range("2026-07-01", until, freq="15min", inclusive="left")
    slot = times.hour * 4 + times.minute // 15
    is_open = times.normalize().isin(pd.DatetimeIndex(open_dates)) & (slot >= 40) & (slot < 40 + buckets)
    frame = pd.DataFrame({"created_at": times, "visitors_total": np.where(is_open, 5.0, 0.0)})
    return fr.Feed({"H": frame}, "H", tasks.SensorTask("visitors_total", "MAX", "visitors", "2026-10-01", until), "chronos2")


# The hall opens on 1 October after a stray day on 10 August. Five of the first seven days are open. The reopening is
# known only when 7 October is over, and the forecasts start 28 days after 1 October.
def test_a_reopening_is_known_after_its_week_and_needs_28_days():
    days = ["2026-08-10", *pd.date_range("2026-10-01", "2026-12-19").difference(["2026-10-03", "2026-10-06"])]
    own = hall_feed(days)

    def reason(time: str) -> str:
        return fr.issue_inputs(own.before(pd.Timestamp(time)), pd.Timestamp(time), "chronos2", []).reason

    assert reason("2026-08-20") == reason("2026-10-07 18:00") == "hall_closed"
    assert reason("2026-10-08") == reason("2026-10-28 18:00") == "short_season"
    assert reason("2026-10-29") == "ok"


# Four open days of seven are no reopening, and 15 nonzero buckets are no open day.
@pytest.mark.parametrize("days, buckets", [(4, 16), (7, 15)])
def test_too_little_activity_is_no_reopening(days, buckets):
    dates = [d + pd.Timedelta(days=7 * w) for w in range(8) for d in pd.date_range("2026-10-01", periods=days)]
    own = hall_feed(dates, "2026-12-01", buckets)
    issue = pd.Timestamp("2026-11-25")
    assert fr.issue_inputs(own.before(issue), issue, "chronos2", []).reason == "hall_closed"


# The hall reopens on 1 December: its window up to the cutoff is shorter than the 14 days the January report asks
# for. The issues from 29 December on were possible at the time and stay.
def test_a_window_too_short_to_report_is_still_issued():
    own = hall_feed(pd.date_range("2026-12-01", "2027-01-03"), "2027-01-04")
    issue = pd.Timestamp("2026-12-29")
    assert tasks.january_tasks({name: own_frame(own) for name in tasks.TASKS},
                               pd.Timestamp("2027-01-04"))[1]["EISHALLE"]["status"] == "too short"
    assert fr.issue_inputs(own.before(issue), issue, "chronos2", []).reason == "ok"


# The raw rows behind a hall_feed, as january_tasks takes them.
def own_frame(own: fr.Feed) -> pd.DataFrame:
    return pd.DataFrame({"created_at": own._target.index, "visitors_total": own._target.to_numpy(),
                         "temperature": 1.0})


# After its last event the hall is silent. The count is held for 2 hours and is then 0, without waiting for the next
# event. The harness only knows the grid up to the last event in its data.
def test_a_silent_evening_is_zero_at_once(feedback_world):
    issue = pd.Timestamp("2026-04-10 00:00")
    own = feed(feedback_world, "HALL").before(issue)
    assert own.target.index[-1] == pd.Timestamp("2026-04-09 18:45")
    series = fr.history(own, issue)
    assert series.index[-1] == issue - STEP and (series.loc["2026-04-09 21:00":] == 0).all()
    assert (series.loc["2026-04-09 19:00":"2026-04-09 20:45"] > 0).all()


# 25 October 2026 has 25 local hours. The mask follows local time: the open slots move by an hour in UTC.
def test_the_opening_mask_follows_local_time_over_the_clock_change():
    own = hall_feed(pd.date_range("2026-07-15", "2026-11-30"))
    for issue, first in (("2026-10-24", 40), ("2026-10-26", 44)):
        issue = pd.Timestamp(issue)
        mask = fr.issue_inputs(own.before(issue), issue, "chronos2", []).open_steps
        assert mask.sum() == 16 and np.flatnonzero(mask)[0] == first


# The hall stream dies on 20 April at 08:30, somebody notices at 20:00, and the end is known on the 21st at 16:00.
# - Before 20:00 the silence looks like an empty hall: the issues go on and the zeros count.
# - From 20:00 to 24 hours after the end nothing is issued, and the affected buckets never count.
def test_an_outage_acts_from_the_time_it_was_known(feedback_world):
    position, log = causal_replay(feedback_world, "HALL", "chronos2", "2026-04-12", "2026-04-26")
    skipped = {t for t, reason in reasons(log).items() if reason == "known_outage"}
    assert skipped == set(pd.date_range("2026-04-21 00:00", "2026-04-22 12:00", freq="6h"))
    assert reasons(log)[pd.Timestamp("2026-04-20 18:00")] == "ok"
    counted = pd.DataFrame(log.contributions)
    counted["target"] = counted["issue"] + (counted["step"] - 1) * STEP
    down = counted[(counted["target"] >= "2026-04-20 08:30") & (counted["target"] < "2026-04-21 15:00")]
    early = down[down["reason"] != "unavailable"]
    assert (early["update"] < "2026-04-20 20:00").all() and len(early) and (early["y"] == 0).any()
    lost = down[down["reason"] == "unavailable"]
    assert (lost["update"] == pd.Timestamp("2026-04-21 18:00")).all() and lost["y"].isna().all()
    expected = {(issue, step) for issue in log.raw for step in range(1, 97)
                if pd.Timestamp("2026-04-20 18:00") <= issue + (step - 1) * STEP < pd.Timestamp("2026-04-21 15:00")}
    assert len(lost) == len(expected) and set(zip(lost["issue"], lost["step"])) == expected
    assert not any(row["reason"] == "no_outcome" for row in fr.waiting_rows(position))


# Nobody can say when this outage became known: the causal history stops at its start and says so.
def test_an_outage_without_a_known_date_stops_the_history(feedback_world, tmp_path):
    path = tmp_path / "availability.json"
    path.write_text(json.dumps({"snapshot_id": "sensbee-2026-04-28",
                                "outages": [{**feedback_world.fact, "known_at": None, "end_known_at": None}]}))
    unknown = fr.load_availability(path, "sensbee-2026-04-28")
    position, log = causal_replay(feedback_world, "HALL", "chronos2", "2026-04-18", "2026-04-26", availability=unknown)
    blocked = [row["issue"] for row in log.issues if row["outcome"] == "blocked"]
    assert blocked == list(pd.date_range("2026-04-20 12:00", "2026-04-25 18:00", freq="6h"))
    assert position.clock == pd.Timestamp("2026-04-20 06:00")
    rows, raws = fr.generate(feed(feedback_world, "HALL"), "chronos2", pd.Timestamp("2026-04-18"),
                             pd.Timestamp("2026-04-26"), unknown, feedback_world.double)
    assert [row["issue"] for row in rows if row["status"] == "blocked"] == blocked and max(raws) == position.clock


@pytest.mark.parametrize("change, message", [
    ({"known_at": None}, "INVALID"), ({"evidence": " "}, "INVALID"), ({"sensors": ["OTHER"]}, "INVALID"),
    ({"end_known_at": "2026-04-20 19:00"}, "KNOWN BEFORE"), ({"start": "2026-04-22"}, "start < end"),
    ({"start": "2026-04-20 08:45"}, "NO AVAILABILITY ENTRY"), ({"start": "2026-04-20T08:30+02:00"}, "NAIVE UTC")])
def test_an_unusable_availability_file_is_refused(feedback_world, tmp_path, change, message):
    path = tmp_path / "availability.json"
    path.write_text(json.dumps({"snapshot_id": "sensbee-2026-04-28", "outages": [{**feedback_world.fact, **change}]}))
    with pytest.raises(ValueError, match=message):
        fr.load_availability(path, "sensbee-2026-04-28")


# --- Outcomes

# One pending all-open forecast at 5 with the raw band [1, 9].
def waiting(issue: str, steps=range(1, 97), served=None) -> fr.Pending:
    raw = np.tile(np.arange(1.0, 10.0), (96, 1))
    return fr.Pending(pd.Timestamp(issue), raw, np.ones(96, dtype=bool), served or {"fixed": (1.2,)}, tuple(steps))


# Step 10 is missing at the first update. Steps 1-24 count without it, it waits, and it counts when its value comes.
def test_a_late_value_counts_when_it_arrives_and_blocks_nothing():
    issue, now = pd.Timestamp("2026-08-06"), pd.Timestamp("2026-08-06 06:00")
    observed = pd.Series(5.0, index=pd.date_range(issue, now + 24 * HOURS, freq="15min"))
    observed[issue + 9 * STEP] = np.nan
    resolved, left = fr.resolve_pending((waiting("2026-08-06"),), observed, now)
    assert [step for _, step, _ in resolved] == [*range(1, 10), *range(11, 25)]
    assert left[0].steps == (10, *range(25, 97))
    observed[issue + 9 * STEP] = 7.0
    resolved, left = fr.resolve_pending(left, observed, now + 6 * HOURS)
    assert [(step, y) for _, step, y in resolved][0] == (10, 7.0) and len(resolved) == 25 and left[0].steps[0] == 49


# Every counted outcome of a replay is counted once per arm. Buckets shared by several issues count for each. Steps
# before a gap count although their horizon is never complete.
def test_every_outcome_counts_once_per_issue_and_arm(feedback_world):
    position, log = causal_replay(feedback_world, "AAA_STATION", "chronos2", "2026-03-10", "2026-03-16")
    rows = pd.DataFrame(log.contributions)
    assert not rows.duplicated(["issue", "step", "arm"]).any() and set(rows["arm"]) == set(ARMS)
    one = rows[rows["arm"] == "fixed"].assign(target=lambda r: r["issue"] + (r["step"] - 1) * STEP)
    assert one.groupby("target").size().max() == 4
    cut = one[one["issue"] == "2026-03-11 12:00"]  # its steps 61-68 fall into the gap
    assert cut["step"].tolist() == [*range(1, 61), *range(69, 97)]
    assert (one["target"] + STEP <= one["update"]).all()
    assert (one["update"] == (one["target"] + STEP).dt.ceil("6h")).all()  # at the first update after its bucket
    assert set(position.states["online:0.2"].consumed) == set(zip(one["issue"], one["step"]))


# 12 March 06:00 to 13 March 00:00 is skipped (gap behind). The earlier issues still resolve and move the factor.
def test_a_skipped_issue_still_updates(feedback_world):
    _, log = causal_replay(feedback_world, "AAA_STATION", "chronos2", "2026-03-10", "2026-03-16")
    moved = pd.DataFrame(log.trajectory)
    moved = moved[(moved["arm"] == "online:0.2") & moved["time"].isin(pd.date_range("2026-03-12 06:00", periods=4, freq="6h"))]
    assert len(moved) == 4 and (moved["resolved"] > 0).all() and (moved["factor"] != moved["prior"]).all()


# A forecast with crossed quantiles or a gap is an error of the source.
@pytest.mark.parametrize("spoil", [
    lambda raw: raw[:, ::-1], lambda raw: np.where(raw == raw[5, 5], np.nan, raw), lambda raw: raw[:95]])
def test_a_malformed_forecast_is_refused(feedback_world, spoil):
    own = feed(feedback_world, "BBB_STATION")

    def forecast(issue, inputs):
        return spoil(feedback_world.double([inputs.context], 96, tasks.QUANTILE_LEVELS, 0)[0][0]), "ok"

    with pytest.raises(ValueError, match="INVALID FORECAST"):
        fr.replay(fr.start_position({}, "chronos2", ARMS, ""), pd.Timestamp("2026-04-06"), pd.Timestamp("2026-04-07"),
                  *fr.causal(own, "chronos2", facts(feedback_world)), forecast)


# The miss is judged on the band served at the issue, also after the factor has moved on.
def test_a_replayed_miss_uses_the_served_band(feedback_world):
    _, log = causal_replay(feedback_world, "BBB_STATION", "chronos2", "2026-03-10", "2026-03-14")
    rows = pd.DataFrame(log.contributions)
    for row in rows[rows["arm"] == "online:0.2"].iloc[::37].itertuples():
        raw, factor = log.raw[row.issue][row.step - 1], log.served[row.issue]["online:0.2"][0]
        assert np.isclose(row.low, raw[4] + factor * (raw[0] - raw[4])) and row.miss == (not row.low <= row.y <= row.high)


# With the mask recipe a closed slot is [0, 0]: it is logged as closed and moves no factor.
def test_closed_slots_give_no_feedback(feedback_world):
    _, log = causal_replay(feedback_world, "HALL", MASK, "2026-04-07", "2026-04-11")
    rows = pd.DataFrame(log.contributions)
    closed = rows[rows["reason"] == "closed"]
    assert len(closed) and (closed["arm"] == "").all() and not closed["open"].any()
    assert rows.loc[rows["arm"] != "", "open"].all()
    for row in closed.itertuples():
        assert (log.raw[row.issue][row.step - 1] == 0).all()


# --- Nothing in the future matters

# Changes to everything from the cut on: values, gaps, the neighbour, a new outage report.
def later_values(frames):
    for name, frame in frames.items():
        column = [c for c in frame.columns if c != "created_at"][0]
        frame.loc[frame["created_at"] >= "2026-04-10 06:00", column] += 50.0


def later_gap(frames):
    for name in frames:
        frames[name] = without(frames[name], "2026-04-10 06:00", "2026-04-12")


def later_neighbour(frames):
    frames["AAA_STATION"] = without(frames["AAA_STATION"], "2026-04-10 06:00", "2026-04-28")


# What a log says up to the cut: issues with their input and forecast hashes, outcomes and factors.
def until(log: fr.Log, cut: str) -> tuple:
    keep = [[row for row in rows if row[key] <= pd.Timestamp(cut)] for rows, key in (
        (log.issues, "issue"), (log.contributions, "update"), (log.trajectory, "time"))]
    return tuple(fingerprint(rows) for rows in keep)


@pytest.mark.parametrize("sensor, recipe, change", [
    ("BBB_STATION", "chronos2", later_values), ("BBB_STATION", "chronos2", later_gap),
    ("BBB_STATION", STATIONS, later_neighbour), ("BBB_STATION", STATIONS, later_values),
    ("HALL", MASK, later_values), ("HALL", MASK, later_gap)])
def test_a_changed_future_changes_nothing_before_it(feedback_world, sensor, recipe, change):
    window = ("2026-04-07", "2026-04-13")
    before = causal_replay(feedback_world, sensor, recipe, *window)[1]
    after = causal_replay(feedback_world, sensor, recipe, *window, change=change)[1]
    assert until(before, "2026-04-10 06:00") == until(after, "2026-04-10 06:00")
    assert until(before, "2026-04-13") != until(after, "2026-04-13")  # the change is seen afterwards
    if change is later_gap and sensor != "HALL":  # the benchmark's own rule does look ahead
        frames = load_snapshot(feedback_world.snapshot)
        change(frames)
        table = tasks.origin_table(tasks.target_series(frames[sensor], feedback_world.roster[sensor]),
                                   feedback_world.roster[sensor], "test").set_index("origin")["reason"]
        assert table[pd.Timestamp("2026-04-10 00:00")] == "target_gap"


# Moving the report of the outage by a day changes nothing up to the first report.
def test_a_later_outage_report_changes_nothing_before_it(feedback_world, tmp_path):
    path = tmp_path / "availability.json"
    path.write_text(json.dumps({"snapshot_id": "sensbee-2026-04-28", "outages": [
        {**feedback_world.fact, "known_at": "2026-04-21 20:00", "end_known_at": "2026-04-21 20:00"}]}))
    late = fr.load_availability(path, "sensbee-2026-04-28")
    window = ("2026-04-18", "2026-04-24")
    before = causal_replay(feedback_world, "HALL", MASK, *window)[1]
    after = causal_replay(feedback_world, "HALL", MASK, *window, availability=late)[1]
    assert until(before, "2026-04-20 18:00") == until(after, "2026-04-20 18:00")
    assert until(before, "2026-04-24") != until(after, "2026-04-24")


# --- Restart and continuation

# A replay stopped after any update and continued from its file gives the same rest and the same final file.
@pytest.mark.parametrize("stop", ["2026-04-08 00:00", "2026-04-08 12:00", "2026-04-11 18:00"])
def test_a_restart_continues_exactly(feedback_world, tmp_path, stop):
    window = ("2026-04-06", "2026-04-13")

    def save(position):
        if position.clock == pd.Timestamp(stop):
            fr.checkpoint(tmp_path / "middle.json", position)

    final, whole = causal_replay(feedback_world, "AAA_STATION", STATIONS, *window, after=save)
    middle = fr.resume(tmp_path / "middle.json", {"sensor": "AAA_STATION"})
    again, rest = causal_replay(feedback_world, "AAA_STATION", STATIONS, *window, position=middle)
    for name, key in (("issues", "issue"), ("contributions", "update"), ("trajectory", "time")):
        tail = [row for row in getattr(whole, name) if row[key] > pd.Timestamp(stop)]
        assert tail and fingerprint(tail) == fingerprint(getattr(rest, name))
    assert (fr.checkpoint_text(final) == fr.checkpoint_text(again)) is True
    # Running the finished window again changes nothing.
    assert causal_replay(feedback_world, "AAA_STATION", STATIONS, *window, position=again)[1].issues == []


# The rename fails halfway: the old checkpoint is still there, whole.
def test_an_interrupted_save_keeps_the_previous_checkpoint(feedback_world, tmp_path):
    first, _ = causal_replay(feedback_world, "BBB_STATION", "chronos2", "2026-04-06", "2026-04-08")
    second, _ = causal_replay(feedback_world, "BBB_STATION", "chronos2", "2026-04-08", "2026-04-09", position=first)
    path = tmp_path / "state.json"
    fr.checkpoint(path, first)
    with patch.object(os, "replace", autospec=True, side_effect=KeyboardInterrupt), pytest.raises(KeyboardInterrupt):
        fr.checkpoint(path, second)
    assert fingerprint(fr.encode_position(fr.resume(path, {}))) == fingerprint(fr.encode_position(first))


def test_a_damaged_or_foreign_checkpoint_is_refused(feedback_world, tmp_path):
    position, _ = causal_replay(feedback_world, "BBB_STATION", "chronos2", "2026-04-06", "2026-04-08")
    path = tmp_path / "state.json"
    fr.checkpoint(path, position)
    with pytest.raises(ValueError, match="ANOTHER REPLAY"):
        fr.resume(path, {"sensor": "AAA_STATION"})
    path.write_text(path.read_text().replace('"start":1.2', '"start":1.3', 1))
    with pytest.raises(ValueError, match="DAMAGED"):
        fr.resume(path, {"sensor": "BBB_STATION"})


# True when two positions hold the same state, waiting forecasts and clock.
def same(a: fr.Position, b: fr.Position) -> bool:
    return fingerprint(fr.encode_position(a)) == fingerprint(fr.encode_position(b))


# The last issues of a window wait for outcomes from the next one. They count there when the windows touch, and are
# dropped with the state when more than 24 hours or a new season lie between.
def test_waiting_forecasts_cross_a_window_boundary_with_the_state(feedback_world):
    end = pd.Timestamp("2026-04-09")
    first, _ = causal_replay(feedback_world, "BBB_STATION", "chronos2", "2026-04-06", "2026-04-09")
    carried = fr.continue_position(first, end, end + 24 * HOURS, "")
    assert len(first.pending) == 4 and same(carried, first)
    assert same(fr.continue_position(first, end, end + 24 * HOURS + STEP, ""),
                fr.start_position(first.identity, "chronos2", ARMS, ""))
    assert same(fr.continue_position(first, end, end, "2026"),
                fr.start_position(first.identity, "chronos2", ARMS, "2026"))
    _, log = causal_replay(feedback_world, "BBB_STATION", "chronos2", "2026-04-09", "2026-04-10",
                           position=fr.continue_position(first, end, end, ""))
    assert {row["issue"] for row in log.contributions} >= {f.issue for f in first.pending}


def test_a_hall_season_runs_from_june_to_june():
    assert fr.season_of("visitors", pd.Timestamp("2026-05-31")) == "2025"
    assert fr.season_of("visitors", pd.Timestamp("2026-06-01")) == "2026"
    assert fr.season_of("regular", pd.Timestamp("2026-06-01")) == ""


# --- Stored runs

# The source entries of the world by (recipe, period).
def entries(world, kind: str = "runs") -> dict:
    return {(e["recipe"], e["period"]): e for e in json.loads(world.sources.read_text())[kind]}


# The benchmark history issues exactly at the origins the harness evaluated, from the rebuilt calendar. The last
# three times and the times around a gap are named, not dropped.
def test_the_benchmark_history_is_the_stored_calendar(feedback_world):
    frames = load_snapshot(feedback_world.snapshot)
    entry = entries(feedback_world)["chronos2", "validation"]
    cells = fr.read_run(feedback_world.results / entry["run"], entry["files"], "chronos2", "validation",
                        feedback_world.snapshot, frames)
    assert set(cells) == {(s, d) for s in feedback_world.roster for d in (1, 7, 28)}
    own, cell = fr.Feed(frames, "AAA_STATION", feedback_world.roster["AAA_STATION"], "chronos2"), cells["AAA_STATION", 28]
    decide, observe = fr.benchmark(own, "validation", cell.context_days)
    position = fr.start_position({}, "chronos2", ARMS, "")
    _, log = fr.replay(position, pd.Timestamp("2026-03-01"), pd.Timestamp("2026-03-29"), decide, observe, cell.forecast)
    assert [row["issue"] for row in log.issues if row["outcome"] == "issued"] == cell.origins.tolist()
    counts = pd.Series(reasons(log)).value_counts().to_dict()
    assert counts == {"ok": 101, "target_gap": 4, "recent_gap": 4, "no_full_horizon": 3}
    with pytest.raises(ValueError, match="NO STORED FORECAST"):
        cell.forecast(pd.Timestamp("2026-03-11 18:00"))


# Each change to a stored run is refused, also when the inventory's hash is updated to match it.
@pytest.mark.parametrize("file, change, relock, message", [
    ("forecasts.csv.gz", lambda f: f.assign(y=f["y"] + 1), False, "HASH MISMATCH"),
    ("forecasts.csv.gz", lambda f: f.assign(y=f["y"] + 1), True, "TARGET MISMATCH"),
    ("forecasts.csv.gz", lambda f: pd.concat([f, f.iloc[-1:]]), True, "GRID"),
    ("forecasts.csv.gz", lambda f: f.iloc[96:], True, "GRID"),
    ("forecasts.csv.gz", lambda f: f.assign(origin=f["origin"].where(f.index >= 96, "2026-03-28T06:00:00.000000")), True, "GRID"),
    ("metrics.csv", lambda f: f.assign(scale=f["scale"] * 2), True, "SCALE MISMATCH"),
    ("origins.csv", lambda f: f.assign(valid=True), True, "CALENDAR"),
    ("run.json", {"seed": 1}, True, "SEED"), ("run.json", {"snapshot": {"id": "other"}}, True, "SNAPSHOT"),
    ("run.json", {"code": {"dirty": True, "commit": "a" * 40, "repo": "sensbee_nvp"}}, True, "CLEAN COMMIT")])
def test_an_altered_run_is_refused(feedback_world, tmp_path, file, change, relock, message):
    entry = entries(feedback_world)[STATIONS, "validation"]
    folder = shutil.copytree(feedback_world.results / entry["run"], tmp_path / entry["run"])
    files, record = dict(entry["files"]), json.loads((folder / "run.json").read_text())
    if file == "run.json":
        record.update(change)
    else:
        change(pd.read_csv(folder / file, float_precision="round_trip")).to_csv(folder / file, index=False)
        record["forecasts_sha256"] = sha256_file(folder / "forecasts.csv.gz")
    if relock:
        (folder / "run.json").write_text(json.dumps(record))
        files = {name: sha256_file(folder / name) for name in files}
    with pytest.raises(ValueError, match=message):
        fr.read_run(folder, files, STATIONS, "validation", feedback_world.snapshot, load_snapshot(feedback_world.snapshot))


def test_a_run_of_the_wrong_period_is_refused(feedback_world):
    entry = entries(feedback_world)["chronos2", "test"]
    with pytest.raises(ValueError, match="NOT chronos2 ON validation"):
        fr.read_run(feedback_world.results / entry["run"], entry["files"], "chronos2", "validation",
                    feedback_world.snapshot, load_snapshot(feedback_world.snapshot))


# Widening the raw run here gives the deciles the harness stored when it widened. A shifted reference shows.
def test_the_fixed_arm_equals_the_stored_widened_run(feedback_world, tmp_path):
    entry, wide = entries(feedback_world)["chronos2", "validation"], entries(feedback_world, "fixed")["chronos2", "validation"]
    cells = fr.read_run(feedback_world.results / entry["run"], entry["files"], "chronos2", "validation",
                        feedback_world.snapshot, load_snapshot(feedback_world.snapshot))
    row = fr.fixed_parity(cells, feedback_world.results / wide["run"], wide["files"], "chronos2")
    assert row["rows"] == 96 * sum(len(c.origins) for (_, d), c in cells.items() if d == 28)
    assert row["largest_difference"] < 1e-6 and row["largest_median_difference"] < 1e-6
    moved = {key: dataclasses.replace(cell, raw=np.round(cell.raw, 3)) for key, cell in cells.items()}
    assert fr.fixed_parity(moved, feedback_world.results / wide["run"], wide["files"], "chronos2")["largest_difference"] > 1e-6


# Generated forecasts survive their files, and a replay from them needs the same inputs.
def test_generated_forecasts_replay_only_with_their_own_inputs(feedback_world, tmp_path):
    from benchmark.snapshot import write_raw_csv
    start, end = pd.Timestamp("2026-04-06"), pd.Timestamp("2026-04-10")
    own = feed(feedback_world, "BBB_STATION", STATIONS)
    rows, raws = fr.generate(own, STATIONS, start, end, facts(feedback_world), feedback_world.double)
    write_raw_csv(fr.forecast_table({("BBB_STATION", STATIONS, t): raw for t, raw in raws.items()}), tmp_path / "f.csv.gz")
    pd.DataFrame(rows).to_csv(tmp_path / "issues.csv", index=False)
    source = fr.read_causal(tmp_path / "issues.csv", tmp_path / "f.csv.gz").cell("BBB_STATION", STATIONS)
    decide, observe = fr.causal(own, STATIONS, facts(feedback_world))
    position = fr.start_position({}, STATIONS, ARMS, "")
    _, log = fr.replay(position, start, end, decide, observe, source)
    direct = causal_replay(feedback_world, "BBB_STATION", STATIONS, "2026-04-06", "2026-04-10")[1]
    assert until(log, "2026-04-10") == until(direct, "2026-04-10") and len(raws) == 16

    def change(frames):  # another neighbour value two weeks earlier
        frame = frames["AAA_STATION"]
        frame.loc[frame["created_at"] == "2026-03-25", "temperature"] += 1

    decide, observe = fr.causal(feed(feedback_world, "BBB_STATION", STATIONS, change), STATIONS, facts(feedback_world))
    with pytest.raises(ValueError, match="DIFFERS FROM THE GENERATED"):
        fr.replay(position, start, end, decide, observe, source)


# No completed bucket yet, even if a reading already exists in the current bucket.
def test_empty_prefix_skips_the_issue(feedback_world):
    now = pd.Timestamp("2026-01-01")
    own = feed(feedback_world, "AAA_STATION")
    assert fr.issue_inputs(own.before(now), now, "chronos2", []).reason == "short_history"


# An exception on one scheduled issue must not trigger an unbudgeted second call.
def test_generation_keeps_single_call_failures(feedback_world):
    own = feed(feedback_world, "AAA_STATION")
    start = pd.Timestamp("2026-03-01")
    attempts = []

    def fail_once(contexts, horizon, levels, seed):
        attempts.append(len(contexts))
        if len(attempts) == 1:
            raise RuntimeError("unavailable")
        return feedback_world.double(contexts, horizon, levels, seed)

    rows, raw = fr.generate(own, "chronos2", start, start + 12 * HOURS, facts(feedback_world), fail_once)
    assert attempts == [1, 1]
    assert [r["status"] for r in rows] == ["failed", "ok"]
    assert np.isnan(raw[start]).all() and np.isfinite(raw[start + 6 * HOURS]).all()


# Weather outcomes count for online updates even when all deciles are zero. Rolling fits use nonzero bands.
def test_weather_zero_band_is_online_feedback(feedback_world):
    own = feed(feedback_world, "BBB_STATION")
    start = pd.Timestamp("2026-03-01")
    pos, log = fr.replay(fr.start_position({}, "chronos2", ARMS, ""), start, start + 12 * HOURS,
                         *fr.causal(own, "chronos2", facts(feedback_world)), lambda *_: (np.zeros((96, 9)), "ok"))
    for arm in ("online:0.2", "online-3:0.2"):
        assert len(pos.states[arm].consumed) == 24 and pos.states[arm].factors[0] > 1.2
    assert not pos.states["window:7"].history
    assert sum(r["miss"] for r in log.contributions if r["arm"] == "online:0.2") == 24


# A late report changes the next fit only. Reconstruct the basis from each originally served step.
def test_a_known_outage_leaves_the_next_window_fit(feedback_world):
    first, end = pd.Timestamp("2026-04-14 08:30"), pd.Timestamp("2026-04-15 15:00")
    report = first + pd.Timedelta("11h")
    outage = fr.Outage("HALL", first, end, report, end)

    def cut(frames):
        frames["HALL"] = without(frames["HALL"], first, end)

    _, log = causal_replay(feedback_world, "HALL", "chronos2", "2026-04-09", "2026-04-15 06:00", change=cut,
                           availability=fr.Availability((outage,), ""), arms=["window:7"])
    counted = [r for r in log.contributions if r["reason"] == "counted"]
    bad = [r for r in counted if first <= r["issue"] + (r["step"] - 1) * STEP < end]
    assert bad and all(r["update"] < report for r in bad)
    assert log.trajectory[-2]["basis"] == len(counted)
    assert log.trajectory[-1]["basis"] == len(counted) - len(bad) >= 384


# While the end is unknown the fit leaves out everything since the outage began. Once it is known, the steps after the
# true end are back in the fit. The basis is recounted from the logged contributions.
def test_steps_after_the_true_end_return_to_the_window_fit(feedback_world):
    outage = fr.Outage("HALL", pd.Timestamp("2026-04-14 08:30"), pd.Timestamp("2026-04-14 11:00"),
                       pd.Timestamp("2026-04-14 19:00"), pd.Timestamp("2026-04-16 07:00"))

    def cut(frames):
        frames["HALL"] = without(frames["HALL"], outage.start, outage.end)

    _, log = causal_replay(feedback_world, "HALL", "chronos2", "2026-04-09", "2026-04-17", change=cut,
                           availability=fr.Availability((outage,), ""), arms=["window:7"])
    counted = [(r["update"], r["issue"] + (r["step"] - 1) * STEP) for r in log.contributions if r["reason"] == "counted"]
    for row in log.trajectory:
        now = row["time"]
        end = outage.start if now < outage.known_at else now if now < outage.end_known_at else outage.end
        assert row["basis"] == sum(update <= now and target >= now - pd.Timedelta("7D")
                                   and not outage.start <= target < end for update, target in counted), now


# Enough steps before the outage is known, too few without it: the minimum counts the steps the fit really uses.
def test_the_window_minimum_counts_only_usable_steps(feedback_world):
    known = pd.Timestamp("2026-04-15 05:30")
    outage = fr.Outage("HALL", pd.Timestamp("2026-04-10"), pd.Timestamp("2026-04-15 05:00"), known, known)
    _, log = causal_replay(feedback_world, "HALL", "chronos2", "2026-04-09", "2026-04-15 12:00",
                           availability=fr.Availability((outage,), ""), arms=["window:7"])
    before, after = log.trajectory[-2:]
    assert before["basis"] >= 384 > after["basis"] > 0
    assert before["factor"] != 1.2 and after["factor"] == 1.2


# Confirmed outage steps are terminal. An unobserved weather step remains pending for a later arrival.
def test_outage_and_missing_observation_have_different_fates(feedback_world):
    pos, log = causal_replay(feedback_world, "HALL", "chronos2", "2026-04-20", "2026-04-22", arms=["fixed"])
    lost = {(r["issue"], r["step"]) for r in log.contributions if r["reason"] == "unavailable"}
    assert (pd.Timestamp("2026-04-20 18:00"), 1) in lost
    assert not lost.intersection((p.issue, step) for p in pos.pending for step in p.steps)
    rain, _ = causal_replay(feedback_world, "AAA_STATION", "chronos2", "2026-03-11", "2026-03-13", arms=["fixed"])
    assert any(r["reason"] == "no_outcome" for r in fr.waiting_rows(rain))


# Relocking the inventory does not make the wrong widened reference a validation run.
@pytest.mark.parametrize("damage", ["timestamp", "period", "seed", "snapshot", "context", "decile", "link"])
def test_fixed_reference_needs_validation_identity(feedback_world, tmp_path, damage):
    world = feedback_world
    wide = entries(world, "fixed")["chronos2", "validation"]
    folder = shutil.copytree(world.results / wide["run"], tmp_path / wide["run"])
    record = json.loads((folder / "run.json").read_text())
    if damage == "link":
        (folder / "metrics.csv").unlink()
        (folder / "metrics.csv").symlink_to(world.results / wide["run"] / "metrics.csv")
    elif damage in ("timestamp", "context", "decile"):
        forecasts = folder / "forecasts.csv.gz"
        frame = pd.read_csv(forecasts, float_precision="round_trip")
        column, value = {"timestamp": ("timestamp", "1999-12-01T00:00:00.000000"), "context": ("context", "7d"),
                         "decile": (fr.QUANTILE_COLUMNS[0], np.nan)}[damage]
        frame.loc[0, column] = value
        frame.to_csv(forecasts, index=False)
        record["forecasts_sha256"] = sha256_file(forecasts)
    else:
        record[damage] = {"period": "test", "seed": 9, "snapshot": {"id": "other"}}[damage]
    (folder / "run.json").write_text(json.dumps(record))
    raw = entries(world)["chronos2", "validation"]
    cells = fr.read_run(world.results / raw["run"], raw["files"], "chronos2", "validation",
                        world.snapshot, load_snapshot(world.snapshot))
    with pytest.raises(ValueError, match="TIMESTAMP|VALIDATION|SEED|SNAPSHOT|CONTEXT|SOURCE PATH"):
        fr.fixed_parity(cells, folder, {k: sha256_file(folder / k) for k in wide["files"]}, "chronos2")
