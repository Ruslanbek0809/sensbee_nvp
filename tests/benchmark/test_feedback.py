# Tests for benchmark/feedback.py: when an outcome may count, the three update rules, and the saved state.
# Every number is worked out by hand or compared with benchmark/bands.py. Runs in both environments, without a model.

import json
import math

import numpy as np
import pandas as pd
import pytest

from benchmark.bands import fit_factor, widen
from benchmark.feedback import (
    MIN_WINDOW_STEPS, Contribution, advance, apply_bands, completed, continue_state, counted, decode_state,
    encode_state, initial_state, widen_steps,
)
from benchmark.tasks import HORIZON, QUANTILE_LEVELS, STEP

ISSUE = pd.Timestamp("2026-08-06")
HOURS = pd.Timedelta("1h")
DECILES = tuple(float(q) for q in range(1, 10))  # median 5, raw band [1, 9]
# Deciles of the standard normal distribution.
NORMAL = np.array([-1.2815515655, -0.8416212336, -0.5244005127, -0.2533471031, 0.0,
                   0.2533471031, 0.5244005127, 0.8416212336, 1.2815515655])


# One contribution of an issue with the band [1, 9]: a miss when `miss`, else a hit.
def outcome(step: int, miss: bool = False, issue: pd.Timestamp = ISSUE, y: float | None = None) -> Contribution:
    return Contribution(issue, step, (10.0 if miss else 5.0) if y is None else y, 1.0, 9.0, DECILES)


# Steps first..last of one issue, of which the first `misses` missed the band.
def outcomes(first: int, last: int, misses: int, issue: pd.Timestamp = ISSUE) -> list[Contribution]:
    return [outcome(step, step - first < misses, issue) for step in range(first, last + 1)]


# At 06:00, step 24 (05:45-06:00) has just completed; step 25 starts at 06:00 itself.
def test_a_bucket_counts_only_once_it_is_complete():
    now = ISSUE + 6 * HOURS
    assert completed(ISSUE, 24, now) and not completed(ISSUE, 25, now)
    assert not completed(ISSUE, 24, now - pd.Timedelta("1min"))
    assert not completed(now, 1, now)  # the bucket that starts at the issue time


def test_an_update_refuses_an_outcome_from_an_incomplete_bucket():
    state = initial_state("chronos2", "online", 0.05)
    now = ISSUE + 6 * HOURS
    assert advance(state, now, [outcome(24)])[1][0]["resolved"] == 1
    for early in (outcome(25), outcome(1, issue=now)):
        with pytest.raises(ValueError, match="NOT COMPLETE"):
            advance(state, now, [outcome(24), early])


# Midnight's step 25 and 06:00's step 1 forecast the same bucket. Both count.
def test_two_issues_for_the_same_bucket_are_two_contributions():
    later = ISSUE + 6 * HOURS
    state = initial_state("chronos2", "online", 0.20)
    state, rows = advance(state, ISSUE + 12 * HOURS, [outcome(25, miss=True), outcome(1, issue=later)])
    assert rows[0]["resolved"] == 2 and rows[0]["misses"] == 1
    assert state.factors == (1.20 * math.exp(0.20 * (0.5 - 0.20)),)


# 10 outcomes with 3 misses: m = 0.3, so c = 1.2 * exp(0.05 * 0.1).
def test_online_update_by_hand():
    state, rows = advance(initial_state("chronos2", "online", 0.05), ISSUE + 6 * HOURS, outcomes(1, 10, 3))
    assert state.factors == (1.20 * math.exp(0.05 * (0.3 - 0.20)),)
    assert rows == [{"group": "1-96", "prior": 1.20, "resolved": 10, "misses": 3, "basis": 10,
                     "factor": state.factors[0], "at_bound": False}]
    unchanged, rows = advance(state, ISSUE + 12 * HOURS, [])
    assert unchanged.factors == state.factors and rows[0]["resolved"] == 0


def test_the_band_limits_count_as_hits():
    edges = [outcome(1, y=1.0), outcome(2, y=9.0), outcome(3, y=0.999), outcome(4, y=9.001)]
    assert advance(initial_state("chronos2", "online", 0.05), ISSUE + 6 * HOURS, edges)[1][0]["misses"] == 2


# The served band decides a miss: y = 9.5 misses [1, 9] although the current factor 1.2 would cover it.
def test_a_miss_is_judged_on_the_band_that_was_served():
    state = initial_state("chronos2", "online", 0.05)
    assert apply_bands(np.array([DECILES]), QUANTILE_LEVELS, state)[0, -1] > 9.5
    assert advance(state, ISSUE + 6 * HOURS, [outcome(1, y=9.5)])[1][0]["misses"] == 1


def test_gamma_zero_is_the_fixed_arm():
    still = initial_state("chronos2+stations", "online", 0.0)
    fixed = initial_state("chronos2+stations", "fixed")
    for i in range(1, 9):
        batch = outcomes(1, 24, i, ISSUE + 6 * i * HOURS)
        now = ISSUE + 6 * (i + 1) * HOURS
        still, fixed = advance(still, now, batch)[0], advance(fixed, now, batch)[0]
        assert still.factors == fixed.factors == (1.19,)
    raw = np.random.default_rng(0).normal(size=(HORIZON, 9))
    assert np.array_equal(apply_bands(raw, QUANTILE_LEVELS, still), widen(raw, QUANTILE_LEVELS, 1.19))


@pytest.mark.parametrize("variant", ["online", "online-3"])
def test_constant_misses_and_hits_stop_at_the_bounds(variant):
    for misses, bound in ((HORIZON, 3.0), (0, 1.0)):
        state = initial_state("chronos2", variant, 0.20)
        for day in range(60):
            issue = ISSUE + 24 * day * HOURS
            state, rows = advance(state, issue + 24 * HOURS, outcomes(1, HORIZON, misses, issue))
        assert set(state.factors) == {bound} and all(row["at_bound"] for row in rows)


# Steps 1-4 all miss, 5-24 all hit, 25-96 has 36 of 72 misses.
def test_online3_updates_each_step_group_from_its_own_outcomes():
    state = initial_state("chronos2", "online-3", 0.10)
    batch = outcomes(1, 4, 4) + outcomes(5, 24, 0) + outcomes(25, 96, 36)
    state, rows = advance(state, ISSUE + 24 * HOURS, batch)
    assert [row["group"] for row in rows] == ["1-4", "5-24", "25-96"]
    assert [row["resolved"] for row in rows] == [4, 20, 72] and [row["misses"] for row in rows] == [4, 0, 36]
    assert state.factors == tuple(1.20 * math.exp(0.10 * (m - 0.20)) for m in (1.0, 0.0, 0.5))
    # Only steps 1-24 resolve now: the last group keeps its factor.
    later = ISSUE + 24 * HOURS
    after, _ = advance(state, later + 6 * HOURS, outcomes(1, 24, 0, later))
    assert after.factors[2] == state.factors[2] and after.factors[0] < state.factors[0]


# Steps 4|5 and 24|25 take different factors. The median and the order never move, and negatives stay negative.
def test_bands_use_the_factor_of_their_step_and_keep_the_median():
    raw = np.sort(np.random.default_rng(1).normal(-1, 2, size=(HORIZON, 9)), axis=1)
    wide = widen_steps(raw, QUANTILE_LEVELS, (1.0, 2.0, 3.0))
    for rows, factor in ((slice(0, 4), 1.0), (slice(4, 24), 2.0), (slice(24, 96), 3.0)):
        assert np.array_equal(wide[rows], widen(raw[rows], QUANTILE_LEVELS, factor))
    assert np.array_equal(wide[:, 4], raw[:, 4]) and (np.diff(wide, axis=1) >= 0).all() and wide.min() < raw.min() < 0


def test_a_closed_step_and_a_zero_band_never_count():
    raw = np.array([DECILES, np.zeros(9), DECILES, np.zeros(9)])
    assert counted(raw, np.array([True, True, False, False])).tolist() == [True, False, False, False]


# Random outcomes for the rolling fit: n steps per issue, from the raw band's own scale times 1.4.
def noisy(issue: pd.Timestamp, steps: range, rng: np.random.Generator) -> list[Contribution]:
    return [Contribution(issue, s, float(rng.normal(0, 1.4)), -1.0, 1.0, tuple(NORMAL.tolist())) for s in steps]


@pytest.mark.parametrize("n, fitted", [(MIN_WINDOW_STEPS - 1, False), (MIN_WINDOW_STEPS, True)])
def test_the_rolling_fit_needs_384_steps(n, fitted):
    rng = np.random.default_rng(2)
    batch = [c for i in range(4) for c in noisy(ISSUE + 24 * i * HOURS, range(1, 97), rng)][:n]
    state, rows = advance(initial_state("chronos2", "window", 7), ISSUE + 96 * HOURS, batch)
    expected = fit_factor(np.array([c.y for c in batch]), np.array([c.deciles for c in batch]), QUANTILE_LEVELS)[0]
    assert MIN_WINDOW_STEPS == 384 and expected != 1.20
    assert state.factors == ((expected if fitted else 1.20),) and rows[0]["basis"] == n


# With W = 7 days at `now`, a bucket that starts exactly 7 days earlier counts and the one before it does not. The
# forecasts were issued up to a day before their targets, so the issue date is not what decides.
def test_the_rolling_window_is_cut_on_target_times():
    rng = np.random.default_rng(3)
    state = initial_state("chronos2", "window", 7)
    kept = []
    for i in range(10):
        issue = ISSUE + 24 * i * HOURS + 6 * HOURS
        batch = noisy(issue, range(1, 97), rng)
        kept += batch
        state, _ = advance(state, issue + 24 * HOURS, batch)
    now = state.clock
    inside = [c for c in kept if now - pd.Timedelta(days=7) <= c.target < now]
    assert len(inside) == 7 * 96 and state.history == tuple(inside)
    assert min(c.target for c in state.history) == now - pd.Timedelta(days=7)
    # Move the clock by one issue without new outcomes: the oldest 24 buckets leave, from the middle of an issue.
    state, rows = advance(state, now + 6 * HOURS, [])
    inside = [c for c in inside if c.target >= now + 6 * HOURS - pd.Timedelta(days=7)]
    assert rows[0]["basis"] == len(inside) == 7 * 96 - 24
    assert state.factors[0] == fit_factor(np.array([c.y for c in inside]), np.array([c.deciles for c in inside]),
                                          QUANTILE_LEVELS)[0]


# A value that arrives a day late takes its place in time order, and it leaves the window at its own age.
def test_a_late_outcome_joins_the_rolling_window_in_order():
    rng = np.random.default_rng(5)
    batches = [noisy(ISSUE + 24 * i * HOURS, range(1, 97), rng) for i in range(9)]
    late, on_time = batches[1][10], [c for b in batches[:3] for c in b]
    state = initial_state("chronos2", "window", 7)
    for i in range(3):
        state, _ = advance(state, ISSUE + 24 * (i + 1) * HOURS, [c for c in batches[i] if c != late])
    state, _ = advance(state, ISSUE + 78 * HOURS, [late])
    assert late in state.history and state.history == tuple(on_time)
    for i in range(3, 9):
        state, _ = advance(state, ISSUE + 24 * (i + 1) * HOURS + (6 * HOURS if i == 3 else 0 * HOURS), batches[i])
    cut = state.clock - pd.Timedelta(days=7)
    assert state.history == tuple(c for b in batches for c in b if c.target >= cut) and late not in state.history


def test_a_repeated_delivery_has_no_second_effect():
    state = initial_state("chronos2", "online", 0.10)
    batch = outcomes(1, 24, 24)
    once, _ = advance(state, ISSUE + 6 * HOURS, batch + batch)
    assert once == advance(state, ISSUE + 6 * HOURS, batch)[0]
    again, rows = advance(once, ISSUE + 6 * HOURS, batch)  # the committed update, replayed
    assert again == once and rows == []
    later, rows = advance(once, ISSUE + 12 * HOURS, batch)
    assert later.factors == once.factors and rows[0]["resolved"] == 0


def test_conflicting_or_late_deliveries_are_refused():
    state, _ = advance(initial_state("chronos2", "online", 0.10), ISSUE + 6 * HOURS, outcomes(1, 4, 0))
    with pytest.raises(ValueError, match="CONFLICTING"):
        advance(state, ISSUE + 12 * HOURS, [outcome(1, y=6.0)])
    with pytest.raises(ValueError, match="CONFLICTING"):
        advance(state, ISSUE + 12 * HOURS, [outcome(5), outcome(5, y=6.0)])
    with pytest.raises(ValueError, match="ALREADY COMMITTED"):
        advance(state, ISSUE + 6 * HOURS, [outcome(5)])
    with pytest.raises(ValueError, match="BEFORE THE LAST"):
        advance(state, ISSUE, [])
    with pytest.raises(ValueError, match="NO OUTCOME"):
        advance(state, ISSUE + 12 * HOURS, [outcome(5, y=math.nan)])


# Raw 60 % band, gamma 0.20, a 14-day run-in and the 14 days after it, all fixed before looking at the result.
# The same series with adaptation off stays far below 0.80.
def test_online_brings_a_60_percent_band_to_80_percent():
    raw = np.tile(NORMAL * (0.8416212336 / 1.2815515655), (HORIZON, 1))
    y = np.random.default_rng(0).normal(size=(28, HORIZON))
    reached = {}
    for gamma in (0.20, 0.0):
        state, covered = initial_state("chronos2", "online", gamma), []
        for day in range(28):
            issue = ISSUE + 24 * day * HOURS
            wide = apply_bands(raw, QUANTILE_LEVELS, state)
            low, high = wide[:, 0], wide[:, -1]
            covered.append(np.mean((low <= y[day]) & (y[day] <= high)))
            # Four updates, as in the six-hour schedule.
            for part in range(4):
                steps = range(24 * part + 1, 24 * part + 25)
                batch = [Contribution(issue, s, y[day, s - 1], low[s - 1], high[s - 1], tuple(raw[0])) for s in steps]
                state, _ = advance(state, issue + 6 * (part + 1) * HOURS, batch)
        reached[gamma] = np.mean(covered[14:])
    assert abs(np.mean(np.abs(y) <= 0.8416212336) - 0.60) < 0.02
    assert abs(reached[0.20] - 0.80) <= 0.02 and reached[0.0] < 0.72


def test_state_carries_for_a_gap_of_24_hours_and_resets_after_it():
    state, _ = advance(initial_state("mask0_chronos2_recent_t0.3", "window", 7, season="2025"), ISSUE + 6 * HOURS,
                       outcomes(1, 24, 24))
    end = ISSUE + 6 * HOURS
    assert continue_state(state, end, end + 24 * HOURS, "2025") == state
    fresh = initial_state("mask0_chronos2_recent_t0.3", "window", 7, season="2025")
    assert continue_state(state, end, end + 24 * HOURS + STEP, "2025") == fresh
    renewed = continue_state(state, end, end, "2026")  # a new hall season, without any gap
    assert renewed.season == "2026" and not renewed.consumed and not renewed.history and renewed.factors == (1.12,)
    with pytest.raises(ValueError, match="STARTS BEFORE"):
        continue_state(state, end, end - STEP, "2025")


# A given start factor (the history-length table) survives the reset too.
def test_a_given_start_factor_is_the_reset_value():
    state = initial_state("chronos2+sun", "online", 0.05, start=1.47)
    moved, _ = advance(state, ISSUE + 6 * HOURS, outcomes(1, 24, 24))
    assert state.factors == (1.47,) != moved.factors
    assert continue_state(moved, ISSUE, ISSUE + 48 * HOURS, "").factors == (1.47,)
    with pytest.raises(ValueError, match="NO FROZEN FACTOR"):
        initial_state("chronos2+sun", "online", 0.05)


@pytest.mark.parametrize("variant, setting", [("fixed", None), ("online", 0.05), ("online-3", 0.10), ("window", 7)])
def test_a_saved_state_continues_exactly(variant, setting):
    rng = np.random.default_rng(4)
    state = initial_state("chronos2", variant, setting)
    issues = [ISSUE + 6 * i * HOURS for i in range(24)]
    batches = [noisy(issue, range(1, 25), rng) for issue in issues]
    straight = restarted = state
    for issue, batch in zip(issues, batches):
        straight, rows = advance(straight, issue + 6 * HOURS, batch)
        saved = json.loads(json.dumps(encode_state(restarted)))
        restarted, again = advance(decode_state(saved), issue + 6 * HOURS, batch[::-1])  # another delivery order
        assert again == rows
    assert restarted == straight and json.dumps(encode_state(restarted)) == json.dumps(encode_state(straight))


@pytest.mark.parametrize("change", [
    {"schema": 0}, {"variant": "other"}, {"factors": [1.2, 1.2]}, {"factors": [3.5]}, {"setting": None}, {"extra": 1}])
def test_an_unusable_saved_state_is_refused(change):
    record = encode_state(initial_state("chronos2", "online", 0.05))
    assert decode_state(record) == initial_state("chronos2", "online", 0.05)
    with pytest.raises(ValueError):
        decode_state({**record, **change})


# Redelivery after a checkpoint must agree on the original band and deciles as well as the observation.
@pytest.mark.parametrize("change", [{"low": 6.0}, {"deciles": (0.0, *DECILES[1:])}])
def test_redelivery_authenticates_the_whole_contribution(change):
    original = outcome(1)
    now = ISSUE + 6 * HOURS
    state, _ = advance(initial_state("chronos2", "online", 0.1), now, [original])
    restored = decode_state(json.loads(json.dumps(encode_state(state))))
    assert advance(restored, now, [original]) == (state, [])
    with pytest.raises(ValueError, match="CONFLICTING"):
        advance(restored, now, [original._replace(**change)])
