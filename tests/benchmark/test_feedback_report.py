# Tests for benchmark/feedback_report.py with hand-counted coverages: the choice of settings, the scores of a replay,
# the claim components and their evidence limits, the intervals, and the factor per history length.

import json
import math
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from benchmark import feedback_replay as fr, feedback_report as report, tasks
from benchmark.bands import fit_factor
from benchmark.feedback import RECIPES
from benchmark.inference import ewc
from benchmark.metrics import window_metrics
from benchmark.report import block_bootstrap
from benchmark.snapshot import load_snapshot
from benchmark.tasks import HORIZON, QUANTILE_LEVELS

START = pd.Timestamp("2026-03-30")  # a Monday, 02:00 in Berlin
WEATHER, HALL = ("AAA_STATION", "BBB_STATION"), "HALL"
STATIONS, MASK = fr.STATIONS, fr.MASK
PICKS = {"online": "online:0.05", "online-3": "online-3:0.05", "window": "window:28", "family": "online:0.05"}


# Score rows of one sensor and arm: `covered` of `opened` steps in each forecast of the given times.
def rows(recipe: str, sensor: str, name: str, times, covered: int, opened: int = 96, sql: float = 1.0,
         status: str = "scored") -> pd.DataFrame:
    frame = pd.DataFrame({"recipe": recipe, "sensor": sensor, "issue": times, "arm": name, "status": status,
                          "open": opened, "covered": covered, "SQL": sql, "negative": 0, "quantiles": 864})
    return frame.assign(week=report.weeks(frame["issue"]))


# The issue times of n days.
def times(days: int, start: pd.Timestamp = START) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=4 * days, freq="6h")


# --- Selection



# Exactly 0.01 above the best is still a tie, one part in a billion more is not. As floats, 0.07 - 0.06 > 0.01.
def test_a_tie_reaches_exactly_one_percentage_point():
    base = {name: Fraction(1, 2) for name in report.CANDIDATES}
    base.update({"online:0.02": Fraction(6, 100), "online:0.05": Fraction(7, 100), "window:7": Fraction(6, 100),
                 "window:28": Fraction(7, 100)})
    picks, table = report.choose(base)
    assert 0.07 - 0.06 > 0.01 and picks["online"] == "online:0.05" and picks["window"] == "window:28"
    assert [r["arm"] for r in table if r["variant"] == "online" and r["tied"]] == ["online:0.02", "online:0.05"]
    base.update({"online:0.05": Fraction(7, 100) + Fraction(1, 10 ** 9),
                 "window:28": Fraction(7, 100) + Fraction(1, 10 ** 9)})
    picks, _ = report.choose(base)
    assert picks["online"] == "online:0.02" and picks["window"] == "window:7"


# Without 0.05 or 28 days among the tied: the smallest gamma, the longest window.
def test_other_ties_take_the_smallest_gamma_and_the_longest_window():
    base = {name: Fraction(1, 2) for name in report.CANDIDATES}
    base.update({"online:0.1": Fraction(3, 100), "online:0.2": Fraction(2, 100), "window:7": Fraction(2, 100),
                 "window:14": Fraction(3, 100)})
    picks, _ = report.choose(base)
    assert picks["online"] == "online:0.1" and picks["window"] == "window:14"


# Online's own best is 0.050 at gamma 0.10, tied with 0.05 at 0.058, so its table pick is 0.05. Over both variants the
# best is online-3 at 0.044: gamma 0.05 (0.058) is out, 0.10 (0.050) stays, and online goes before online-3.
def test_the_family_winner_comes_from_all_eight_candidates():
    base = {name: Fraction(1, 2) for name in report.CANDIDATES}
    base.update({"online:0.1": Fraction(50, 1000), "online:0.05": Fraction(58, 1000),
                 "online-3:0.2": Fraction(44, 1000)})
    picks, table = report.choose(base)
    assert picks == {"online": "online:0.05", "online-3": "online-3:0.2", "window": "window:28", "family": "online:0.1"}
    assert [r["arm"] for r in table if r["family_tied"]] == ["online:0.1", "online-3:0.2"]
    named = report.roles(picks)
    assert list(named)[:5] == ["raw", "fixed", "online", "online-3", "window"] and named["family winner"] == "online:0.1"
    assert "family winner" not in report.roles(PICKS)
    # online-3 wins when no online candidate is near it.
    base.update({"online-3:0.2": Fraction(1, 1000)})
    assert report.choose(base)[0]["family"] == "online-3:0.2"


# Scores of every candidate: 28 days per sensor. In the run-in every step is covered, which must not matter.
def validation(share: dict[str, tuple[int, int]], drop=None) -> tuple[pd.DataFrame, dict]:
    parts = []
    for recipe, sensors in fr.populations().items():
        for sensor in sensors:
            covered, opened = share[sensor]
            for name in report.CANDIDATES:
                parts += [rows(recipe, sensor, name, times(14), opened, opened),
                          rows(recipe, sensor, name, times(14, START + pd.Timedelta(days=14)), covered, opened)]
    scores = pd.concat(parts, ignore_index=True)
    return scores if drop is None else drop(scores), dict.fromkeys((*WEATHER, HALL), START)


# Errors 0.05, 0.05 and 0.55 with 100, 100 and 10 open steps. Equal sensor weights give 0.65 / 3. Pooled steps would
# give |(85 + 75 + 2.5) / 210 - 0.80| = 0.026, and the run-in would pull everything towards 1.
def test_the_objective_weights_sensors_equally_after_the_run_in(feedback_world):
    scores, starts = validation({"AAA_STATION": (85, 100), "BBB_STATION": (75, 100), HALL: (1, 4)})
    chosen, table = report.select(scores, starts)
    plain = table[table["recipe"] == "chronos2"]
    assert np.allclose(plain["objective"], (0.05 + 0.05 + 0.55) / 3) and chosen["chronos2"]["reason"] == ""
    assert np.allclose(table.loc[table["recipe"] == MASK, "objective"], 0.55)
    assert json.loads(plain["origins"].iloc[0]) == {s: 56 for s in (*WEATHER, HALL)}


LATE = START + pd.Timedelta(days=20)


@pytest.mark.parametrize("change, reason", [
    (lambda s: s[~((s["sensor"] == "AAA_STATION") & (s["arm"] == "window:7"))], "no scored steps for window:7"),
    (lambda s: s[~((s["sensor"] == "AAA_STATION") & (s["arm"] == "online:0.1") & (s["issue"] == LATE))],
     "different forecasts for online:0.1"),
    (lambda s: s[s["sensor"] != "AAA_STATION"], "no scored steps"),
    (lambda s: pd.concat([s, rows("chronos2", "AAA_STATION", "", [LATE], 0, status="failed")]), "failed or blocked"),
    (lambda s: pd.concat([s, rows("chronos2", "AAA_STATION", "", [LATE], 0, status="blocked")]), "failed or blocked")])
def test_missing_support_prevents_a_choice(feedback_world, change, reason):
    share = dict.fromkeys((*WEATHER, HALL), (80, 96))
    chosen, table = report.select(*validation(share, change))
    assert chosen["chronos2"]["picks"] == {} and reason in chosen["chronos2"]["reason"]
    assert table.loc[table["recipe"] == "chronos2", "reason"].str.contains(reason).all()
    assert chosen[MASK]["picks"]["family"] == "online:0.05"  # the other recipes keep their choice


# A failure in the run-in is no part of the support.
def test_a_failure_in_the_run_in_does_not_prevent_a_choice(feedback_world):
    share = dict.fromkeys((*WEATHER, HALL), (80, 96))
    early = rows("chronos2", "AAA_STATION", "", [START], 0, status="failed")
    assert report.select(*validation(share, lambda s: pd.concat([s, early])))[0]["chronos2"]["picks"]


# In the real periods Schwimmhalle's validation ends inside Eishalle's test, and the weather validation ends in August.
# Only the stations recipe is older than its October test. Everything is older than January.
def test_settings_overlap_the_october_windows_of_the_halls():
    starts = {s: tasks.period_bounds(t, "test")[0] for s, t in tasks.TASKS.items()}
    assert {r: report.chronological(r, starts) for r in RECIPES} == {"chronos2": False, STATIONS: True, MASK: False}
    assert all(report.chronological(r, dict.fromkeys(starts, pd.Timestamp("2026-10-01"))) for r in RECIPES)


# --- Scores

# One forecast with the raw band [1, 9] around 5, for a sensor whose outcomes are given.
def one_forecast(y, opened, factor=1.0, end="2026-04-26") -> tuple[pd.DataFrame, np.ndarray]:
    raw = np.tile(np.arange(1.0, 10.0), (HORIZON, 1))
    raw[~opened] = 0.0
    past = pd.Series(np.arange(28 * 96) % 97, index=pd.date_range(end=START - tasks.STEP, periods=28 * 96, freq="15min"))
    truth = pd.concat([past.astype(float), pd.Series(y, index=pd.date_range(START, periods=HORIZON, freq="15min"))])
    log = fr.Log(issues=[{"issue": START, "outcome": "issued", "reason": "ok"}], raw={START: raw},
                 open_steps={START: opened}, served={START: {"fixed": (factor,)}})
    task = tasks.SensorTask("visitors_total", "MAX", "visitors", "2026-03-29", "2026-04-26")
    return report.score(log, truth, task, pd.Timestamp(end)), raw


# 40 open steps, 30 of them inside [1, 9]. The 56 closed steps are covered by their [0, 0] band and count for SQL only.
def test_coverage_counts_open_steps_and_sql_counts_all():
    opened = np.arange(HORIZON) < 40
    y = np.where(opened, np.where(np.arange(HORIZON) < 30, 5.0, 20.0), 0.0)
    scored, raw = one_forecast(y, opened)
    row = scored.iloc[0]
    assert (row["status"], row["open"], row["covered"]) == ("scored", 40, 30)
    assert row["SQL"] == window_metrics(y, raw, QUANTILE_LEVELS, row["scale"], (96,))[0]["SQL"]
    assert row["SQL"] < window_metrics(y[:40], raw[:40], QUANTILE_LEVELS, row["scale"], (40,))[0]["SQL"]


# A [0, 0] band in an open step (the mask saw it closed, visitors came) is a miss, not a step to leave out.
def test_an_open_step_missed_by_a_zero_band_is_a_miss():
    opened = np.ones(HORIZON, dtype=bool)
    log_raw = np.tile(np.arange(1.0, 10.0), (HORIZON, 1))
    log_raw[:6] = 0.0
    scored, _ = one_forecast(np.full(HORIZON, 5.0), opened)
    assert scored.iloc[0]["covered"] == 96
    truth = pd.Series(5.0, index=pd.date_range(START - pd.Timedelta(days=28), periods=29 * 96, freq="15min"))
    log = fr.Log(issues=[{"issue": START, "outcome": "issued"}], raw={START: log_raw}, open_steps={START: opened},
                 served={START: {"fixed": (3.0,)}})
    row = report.score(log, truth, tasks.SensorTask("v", "MAX", "visitors", "2026-03-29", "2026-04-26"),
                       pd.Timestamp("2026-04-26")).iloc[0]
    assert (row["open"], row["covered"]) == (96, 90)
    assert math.isnan(row["scale"]) and math.isnan(row["SQL"]) and row["QL"] > 0  # a flat history has no scale


# Negative quantiles stay: the factor 2 moves q0.1 to -3 and q0.2, q0.3 to -1 and 1.
def test_an_unfinished_or_gapped_horizon_is_not_scored():
    opened = np.ones(HORIZON, dtype=bool)
    y = np.full(HORIZON, 5.0)
    row = one_forecast(y, opened, factor=2.0)[0].iloc[0]
    assert row["status"] == "scored" and row["negative"] == 2 * HORIZON
    assert one_forecast(y, opened, end="2026-03-30 18:00")[0].iloc[0]["status"] == "censored"
    y[50] = np.nan
    gapped = one_forecast(y, opened)[0].iloc[0]
    assert gapped["status"] == "incomplete" and math.isnan(gapped["covered"])


# --- Weeks and claims

# Berlin weeks: 22:00 UTC on Sunday 5 April is Monday there. Eleven forecasts are too few, twelve are enough.
def test_a_week_needs_twelve_forecasts_with_open_steps():
    assert report.weeks(pd.DatetimeIndex(["2026-04-05 21:45", "2026-04-05 22:00"])) == ["2026-W14", "2026-W15"]
    scores = pd.concat([rows("chronos2", HALL, "fixed", times(3), 60, 80),
                        rows("chronos2", HALL, "fixed", times(3, START + pd.Timedelta(days=7))[:11], 60, 80),
                        rows("chronos2", HALL, "fixed", times(3, START + pd.Timedelta(days=14))[:11], 60, 80),
                        rows("chronos2", HALL, "fixed", times(3, START + pd.Timedelta(days=14))[11:], 0, 0)])
    table = report.weekly(scores)
    assert table["qualifies"].tolist() == [True, False, False] and table["origins"].tolist() == [12, 11, 11]


# Scores for every component over `days` days. Arm → covered steps of 100 per forecast in odd and even weeks.
def claim_scores(shares: dict[str, tuple[int, int]], days: int = 28, sql: dict | None = None) -> pd.DataFrame:
    parts = []
    for recipe, sensors in fr.populations().items():
        for sensor in sensors:
            for name, (odd, even) in shares.items():
                for week in range(math.ceil(days / 7)):
                    span = times(min(7, days - 7 * week), START + pd.Timedelta(days=7 * week))
                    parts.append(rows(recipe, sensor, name, span, (odd, even)[week % 2], 100, (sql or {}).get(name, 1.0)))
    return pd.concat(parts, ignore_index=True)


# The verdict per quantity (the worst over the components) and the overall answer of claim 6b.
def judge(scores: pd.DataFrame, issues: pd.DataFrame | None = None, confirmatory: bool = True,
          picks: dict | None = None, start: str = "2026-03-30") -> tuple[dict, str, pd.DataFrame]:
    issues = pd.DataFrame({"recipe": [], "sensor": [], "outcome": []}) if issues is None else issues
    table = pd.DataFrame(report.claim6b(scores, report.weekly(scores), issues, picks or dict.fromkeys(RECIPES, PICKS),
                                        dict.fromkeys((*WEATHER, HALL), pd.Timestamp(start)), confirmatory))
    parts = table[table["quantity"] != "overall"]
    return {q: set(v) for q, v in parts.groupby("quantity")["verdict"]}, table["verdict"].iloc[-1], table


# Winner: weeks at 0.74 and 0.76, so coverage 0.75, weekly error 0.05. Fixed: 0.76 and 0.94, coverage 0.85, weekly 0.09.
# Both coverages are 0.05 away: "at least as close" holds at equality, although the winner's float is the larger one.
def test_claim_6b_by_hand(feedback_world):
    scores = claim_scores({"online:0.05": (74, 76), "fixed": (76, 94)}, sql={"online:0.05": 1.01})
    verdicts, overall, table = judge(scores)
    assert verdicts == {"coverage error": {"supported"}, "weekly error": {"supported"}, "SQL": {"supported"}}
    assert abs(0.75 - 0.80) > abs(0.85 - 0.80) and overall == "confirmed" and len(table) == 4 * 3 + 1
    row = table[table["quantity"] == "weekly error"].iloc[0]
    assert np.isclose(row["value"], 0.05) and np.isclose(row["threshold"], 0.09)
    assert judge(scores, confirmatory=False)[1] == "not confirmed"  # October can't confirm it


# An equal weekly error isn't smaller, and 1.0101 is more than 1 % above 1.
def test_claim_6b_needs_a_strictly_smaller_weekly_error_and_bounded_sql(feedback_world):
    same = judge(claim_scores({"online:0.05": (78, 78), "fixed": (82, 82)}))
    assert same[0]["weekly error"] == {"contrary"} and same[0]["coverage error"] == {"supported"}
    worse = judge(claim_scores({"online:0.05": (78, 80), "fixed": (72, 90)}, sql={"online:0.05": 1.0101}))
    assert worse[0]["SQL"] == {"contrary"} and same[1] == worse[1] == "not confirmed"


# Three qualifying weeks, a blocked forecast, an undefined SQL, settings from inside the window, or no settings: each
# prevents confirmation and says why. A contrary number stays contrary.
def test_claim_6b_needs_complete_evidence(feedback_world):
    good = {"online:0.05": (78, 80), "fixed": (72, 90)}
    short = judge(claim_scores(good, days=23))
    assert short[0]["weekly error"] == {"incomplete"} and "3 of 4 weeks" in short[2]["limitations"].iloc[0]
    blocked = judge(claim_scores(good), pd.DataFrame({"recipe": [MASK], "sensor": [HALL], "outcome": ["blocked"]}))
    assert blocked[0]["SQL"] == {"supported", "incomplete"} and blocked[1] == "not confirmed"
    undefined = claim_scores(good)
    undefined.loc[(undefined["recipe"] == STATIONS) & (undefined["issue"] == START), "SQL"] = np.nan
    assert judge(undefined)[0]["SQL"] == {"supported", "incomplete"} and judge(undefined)[1] == "not confirmed"
    early = judge(claim_scores(good), start="2026-03-28")
    assert early[1] == "not confirmed" and early[2]["limitations"].iloc[0] == "settings overlap a test window"
    unlocked = judge(claim_scores(good), picks={**dict.fromkeys(RECIPES, PICKS), MASK: {}})
    assert unlocked[1] == "not confirmed" and "no locked settings" in set(unlocked[2]["limitations"])
    contrary = judge(claim_scores({"online:0.05": (60, 60), "fixed": (80, 80)}, days=23))
    assert contrary[0]["coverage error"] == {"contrary"}


# SQL that is undefined on the fixed arm only leaves nothing to compare with, so no quantity there counts as supported.
def test_claim_6b_needs_the_sql_of_the_fixed_arm(feedback_world):
    scores = claim_scores({"online:0.05": (78, 80), "fixed": (72, 90)})
    scores.loc[(scores["recipe"] == STATIONS) & (scores["arm"] == "fixed") & (scores["issue"] == START), "SQL"] = np.nan
    table = judge(scores)[2]
    assert set(table.loc[table["recipe"] == STATIONS, "verdict"]) == {"incomplete"}


# No hall in the period: its components lack everything and can't pass.
def test_claim_6b_does_not_pass_without_the_halls(feedback_world):
    scores = claim_scores({"online:0.05": (78, 80), "fixed": (72, 90)})
    verdicts, overall, table = judge(scores[scores["sensor"] != HALL])
    assert overall == "not confirmed" and set(table.loc[table["type"] == "visitors", "verdict"]) == {"incomplete"}


# Coverage 0.77 is exactly 0.03 away and holds; one step less doesn't. Only the fixed arm counts, whatever the rest is.
def test_claim_6_uses_the_fixed_plain_band_only(feedback_world):
    def verdicts(fixed: int, online: int) -> list:
        scores = claim_scores({"fixed": (fixed, fixed), "raw": (70, 70), "online:0.05": (online, online)})
        return report.claim6(scores, report.weekly(scores))

    table = pd.DataFrame(verdicts(77, 0))
    assert set(table["verdict"]) == {"supported"} and table.loc[table["judged"], "recipe"].unique().tolist() == ["chronos2"]
    assert verdicts(77, 0) == verdicts(77, 80) and (table["raw_COV80"] == 0.70).all()
    assert {r["verdict"] for r in verdicts(76, 80)} == {"contrary"}


# --- Contrasts and tables

# Per-forecast differences of one sensor against the fixed arm, as contrasts() sees them.
def contrast(first, second, opened=96, when=None) -> dict:
    when = times(28) if when is None else when
    scores = pd.concat([rows("chronos2", "AAA_STATION", n, when, 0, opened).assign(SQL=v, covered=np.round(np.asarray(v) * 10))
                        for n, v in (("online:0.05", first), ("fixed", second))])
    table = report.contrasts(scores, dict.fromkeys(RECIPES, PICKS))
    return table[(table["sensor"] == "AAA_STATION") & (table["recipe"] == "chronos2") & (table["variant"] == "online")
                 & (table["metric"] == "SQL")].iloc[0].to_dict()


# The effect and its intervals are the ones of the shared implementations, also with a 5-day gap in the calendar.
def test_contrasts_use_the_shared_intervals(feedback_world):
    rng = np.random.default_rng(0)
    when = times(28).delete(range(40, 60))
    a, b = rng.normal(5, 1, len(when)), rng.normal(5, 1, len(when))
    row, a, b = contrast(a, b, when=when), pd.Series(a, index=when), pd.Series(b, index=when)
    effect, (_, low, high) = ewc(a, b), block_bootstrap(a - b)
    assert (row["difference"], row["low_ewc"], row["high_ewc"]) == (effect["mean"], effect["low"], effect["high"])
    assert (row["low_block7"], row["high_block7"]) == (low, high) and row["origins"] == 92
    assert row["note_ewc"] == row["note_block7"] == row["note_day"] == ""


# 10 days are too short, equal and constant differences have no spread, and two days 40 days apart leave empty draws.
def test_contrasts_name_why_an_interval_is_missing(feedback_world):
    noise = np.random.default_rng(1).normal(5, 1, 160)
    assert contrast(noise[:40], noise[40:80], when=times(10))["note_ewc"] == "shorter than 14 days"
    assert contrast(noise[:112], noise[:112])["note_ewc"] == "identical losses"
    constant = contrast(noise[:112] + 0.5, noise[:112])
    assert constant["note_ewc"] == "constant difference" and np.isclose(constant["difference"], 0.5)
    ends = times(1).append(times(1, START + pd.Timedelta(days=40)))
    assert contrast(noise[:8], noise[8:16], when=ends)["note_block7"] == "empty draw"
    undefined = contrast(np.where(np.arange(112) == 3, np.nan, noise[:112]), noise[:112])
    assert undefined["note_ewc"] == "undefined scores" and math.isnan(undefined["difference"])


# Forecasts with 10 of 10 and 0 of 90 open steps covered: their mean coverage is 0.5, the pooled one 0.1. The two are
# different quantities. A forecast without open steps has no coverage of its own and is left out.
def test_the_coverage_contrast_weights_forecasts_equally(feedback_world):
    parts = []
    for name, first in (("online:0.05", 10), ("fixed", 0)):
        for i, (covered, opened) in enumerate(((first, 10), (0, 90), (0, 0))):
            parts.append(rows("chronos2", HALL, name, [START + pd.Timedelta(hours=6 * i)], covered, opened))
    scores = pd.concat(parts)
    table = report.contrasts(scores, dict.fromkeys(RECIPES, PICKS))
    row = table[(table["sensor"] == HALL) & (table["recipe"] == "chronos2") & (table["metric"] == "coverage")].iloc[0]
    assert row["difference"] == 0.5 and row["origins"] == 2
    assert report.summary(scores, report.weekly(scores), "chronos2", HALL, "online:0.05")["coverage"] == Fraction(1, 10)


# A factor at a bound in 2 of 10 issues is flagged, in 1 of 10 it isn't. Skipped times don't enter the factor numbers.
@pytest.mark.parametrize("bound, flagged", [(2, True), (1, False)])
def test_the_table_flags_a_factor_at_its_bound(feedback_world, bound, flagged):
    when = pd.date_range(START, periods=12, freq="6h")
    parts = {"scores": [], "issues": [], "trajectory": []}
    for recipe, sensors in fr.populations().items():
        for sensor in sensors:
            for name in ("raw", "fixed", "online:0.05", "online-3:0.05", "window:28"):
                parts["scores"].append(rows(recipe, sensor, name, when[:10], 48))
                factors = np.where(np.arange(12) < bound, 3.0, 1.5)
                factors[10:] = 3.0
                parts["trajectory"].append(pd.DataFrame({"recipe": recipe, "sensor": sensor, "arm": name, "time": when,
                                                         "group": "1-96", "factor": factors}))
            parts["issues"].append(pd.DataFrame({"recipe": recipe, "sensor": sensor, "issue": when, "reason": "ok",
                                                 "outcome": ["issued"] * 10 + ["skipped"] * 2}))
    scores, issues, trajectory = (pd.concat(p, ignore_index=True) for p in parts.values())
    none = pd.DataFrame({"recipe": [], "sensor": [], "arm": [], "reason": []})
    table = report.comparison(scores, report.weekly(scores), issues, none, trajectory, dict.fromkeys(RECIPES, PICKS))
    own = table[(table["sensor"] == HALL) & (table["recipe"] == MASK)].set_index("variant")
    assert own["at_bound"].to_dict() == {"raw": False, "fixed": False, **dict.fromkeys(("online", "online-3", "window"), flagged)}
    assert json.loads(own.loc["online", "bound_share"]) == {"1-96": bound / 10}
    assert (own.loc["online", "issued"], own.loc["online", "skipped"], own.loc["online", "COV80"]) == (10, 2, 0.5)
    assert (table["descriptive"]).all() and len(own) == 5
    kinds = table[(table["sensor"] == "") & (table["recipe"] == "chronos2") & (table["variant"] == "fixed")]
    assert kinds.set_index("type")["sensors"].to_dict() == {"regular": 2, "visitors": 1}


# --- History lengths

# Each cell's factor is the fit on its own validation forecasts, sun uses plain's gamma, and the settled level is the
# median over the second half of the test window. A cell without a run, or without a locked gamma, says so.
def test_each_history_length_gets_its_own_factor(feedback_world):
    frames, entries = load_snapshot(feedback_world.snapshot), json.loads(feedback_world.sources.read_text())["runs"]
    cells = {(e["recipe"], e["period"]): fr.read_run(feedback_world.results / e["run"], e["files"], e["recipe"], e["period"],
                                                     feedback_world.snapshot, frames)
             for e in entries if e["recipe"] in ("chronos2", "chronos2+sun")}
    del cells["chronos2", "test"][HALL, 1]
    gammas = {"chronos2": 0.2, STATIONS: 0.05}
    table = report.by_history(cells, gammas, frames).set_index(["recipe", "sensor", "days"]).sort_index()
    assert len(table) == 3 * 3 + 2 * 3 + 2 * 3
    assert not table.loc[STATIONS, "available"].any() and not table.loc[("chronos2", HALL, 1), "available"]
    assert table.loc["chronos2+sun", "gamma"].eq(0.2).all() and table.loc[STATIONS, "gamma"].eq(0.05).all()
    own, row = cells["chronos2+sun", "validation"]["AAA_STATION", 7], table.loc[("chronos2+sun", "AAA_STATION", 7)]
    assert row["validation_factor"] == fit_factor(own.y.ravel(), own.raw.reshape(-1, 9), QUANTILE_LEVELS)[0] > 1
    # Rebuild one settled level by hand from an independent replay.
    tested = cells["chronos2+sun", "test"]["AAA_STATION", 7]
    feed = fr.Feed(frames, "AAA_STATION", tasks.TASKS["AAA_STATION"], "chronos2")
    position = fr.start_position({}, "chronos2+sun", ["online:0.2"], "", start=row["validation_factor"])
    _, log = fr.replay(position, pd.Timestamp("2026-03-29"), pd.Timestamp("2026-04-26"),
                       *fr.benchmark(feed, "test", tested.context_days), tested.forecast)
    late = [f["online:0.2"][0] for t, f in log.served.items() if t >= pd.Timestamp("2026-04-12")]
    assert row["second_half_median"] == np.median(late) and row["second_half_issues"] == len(late) < len(tested.origins)
    unlocked = report.by_history(cells, {STATIONS: 0.05}, frames)
    assert set(unlocked.loc[unlocked["recipe"] != STATIONS, "reason"]) == {"no locked gamma"}


# One required failed issue prevents a complete claim even with a good partial estimate.
def test_claim6_preserves_a_failed_required_issue(feedback_world):
    scores = claim_scores({"fixed": (80, 80), "raw": (69, 69)})
    key = (scores["recipe"] == "chronos2") & (scores["sensor"] == WEATHER[0]) & (scores["issue"] == START)
    failed = rows("chronos2", WEATHER[0], "", [START], 0, status="failed")
    scores = pd.concat([scores[~key], failed], ignore_index=True)
    table = report.claim6(scores, report.weekly(scores))
    assert table[0]["fixed_COV80"] == 0.8
    assert table[0]["verdict"] == "incomplete" and "failed" in table[0]["limitations"]
    assert table[1]["verdict"] == "supported"


# The winner and Fixed must share every scored key, open step count and qualifying week.
@pytest.mark.parametrize("damage", ["week", "open", "duplicate", "origin"])
def test_claim6b_requires_identical_support(feedback_world, damage):
    data = claim_scores({"online:0.05": (78, 80), "fixed": (72, 90)})
    fixed = (data["arm"] == "fixed") & (data["recipe"] == MASK)
    first = fixed & (data["issue"] == START)
    if damage == "week":
        data = data[~(fixed & (data["issue"] < START + pd.Timedelta(days=7)))]
    elif damage == "open":
        data.loc[first, "open"] += 1
    elif damage == "duplicate":
        data = pd.concat([data, data[first]], ignore_index=True)
    else:
        data = data[~first]
    _, verdict, table = judge(data)
    assert verdict == "not confirmed"
    assert table.loc[table["recipe"] == MASK, "limitations"].str.contains("unpaired").all()


# An entire recipe without sensors has no objective or dates to compare.
def test_no_settings_without_a_recipe_population(feedback_world, monkeypatch):
    monkeypatch.setattr(tasks, "TASKS", {s: tasks.TASKS[s] for s in WEATHER})
    chosen, _ = report.select(*validation(dict.fromkeys(WEATHER, (80, 96))))
    assert not chosen[MASK]["picks"] and chosen[MASK]["reason"]
    assert chosen[STATIONS]["picks"] and not report.chronological(MASK, dict.fromkeys(WEATHER, START))


# A structurally absent type remains visible when the task builder produces no hall tasks.
def test_claim6b_requires_the_missing_type(feedback_world, monkeypatch):
    monkeypatch.setattr(tasks, "TASKS", {s: tasks.TASKS[s] for s in WEATHER})
    data = claim_scores({"online:0.05": (78, 80), "fixed": (72, 90)})
    _, verdict, table = judge(data)
    absent = table[table["type"] == "visitors"]
    assert verdict == "not confirmed" and set(absent["recipe"]) == {MASK, "chronos2"}
    assert absent["limitations"].str.contains("absent").all()
    assert all(r["verdict"] == "incomplete" for r in report.claim6(data, report.weekly(data))
               if r["type"] == "visitors")


# Twelve origins per week would still give four weeks. Counts use the units of the reported quantity.
def test_claim6b_uses_the_denominator_of_each_quantity(feedback_world):
    data = claim_scores({"online:0.05": (30, 32), "fixed": (27, 38)}).assign(open=40)
    table = judge(data)[2]
    counts = {row.quantity: json.loads(row.denominators)[HALL]
              for row in table[table["recipe"] == MASK].itertuples()}
    assert counts == {"coverage error": 4480, "weekly error": 4, "SQL": 112}
