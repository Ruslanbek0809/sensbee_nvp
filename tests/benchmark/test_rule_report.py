# The operating rule on made-up scores: how a cell is filled, what stops a build, and how a later period is scored.
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from benchmark import runner, tasks
from benchmark.report import block_bootstrap
from benchmark.snapshot import sha256_file, write_raw_csv
from scripts import rule_report as cli

DAYS = (1, 2, 3, 4, 5, 7, 10, 14, 28)
STATIONS = ("FRAUENWALD_WEATHER_STATION", "MANEBACH_WEATHER_STATION", "STUTZERBACH_WEATHER_STATION")
HALLS = ("EISHALLE", "SCHWIMMHALLE")
LONG, RECENT = "mask0_chronos2_t0.3+cal_open", "mask0_chronos2_recent_t0.3"
ORIGINS = pd.date_range("2026-08-06", periods=4 * 28, freq="6h")


# Losses around a level, up on one day and down on the next. The mean stays the level over an even number of days.
# Waves are multiples of 1/64, so that equal levels give exactly equal means.
def _loss(level: float, wave: float = 0.0, origins: pd.DatetimeIndex = ORIGINS) -> pd.Series:
    return pd.Series(level + wave / 64 * (1 - 2 * (np.arange(len(origins)) // 4 % 2)), index=origins)


# Five candidates with one level per sensor. Each candidate waves differently.
def _cell(*levels: tuple) -> dict:
    return {number: {f"S{i}": _loss(level, number) for i, level in enumerate(sensors)}
            for number, sensors in enumerate(levels, 1)}


# A candidate replaces the pick only when it is lower on average and clearly lower on enough sensors.
def test_only_a_clear_improvement_replaces() -> None:
    worse = (9.0, 9.0, 9.0)
    pick, means, trace = cli.fill(_cell((4, 4, 4), (5, 5, 5), (3, 3, 4.5), worse, worse))
    assert pick == 3 and means[3] == pytest.approx(3.5)
    assert [row["supports"] for row in trace if row["candidate"] == 3] == [True, True, False]

    # Lower on average, but clearly lower on one of three stations.
    pick, _, trace = cli.fill(_cell((4, 4, 4), (5, 5, 5), (1, 4.5, 4.5), worse, worse))
    first = [row for row in trace if row["candidate"] == 3]
    assert pick == 1 and {(row["n_support"], row["needed"], row["replaced"]) for row in first} == {(1, 2, False)}
    # One of two halls is enough.
    assert cli.fill(_cell((4, 4), (5, 5), (1, 4.5), (9, 9), (9, 9)))[0] == 3
    # Clearly lower on one hall, but not on average.
    assert cli.fill(_cell((4, 4), (5, 5), (3, 6), (9, 9), (9, 9)))[0] == 1


# Every candidate is compared with the current pick, never with the reference the cell started from.
def test_a_later_candidate_must_beat_the_current_pick() -> None:
    pick, _, trace = cli.fill(_cell((4, 4, 4), (5, 5, 5), (3, 3, 3), (2, 2, 2), (2.5, 2.5, 2.5)))
    assert pick == 4
    assert [(row["candidate"], row["incumbent"]) for row in trace[::3]] == [(3, 1), (4, 3), (5, 4)]
    assert [row["replaced"] for row in trace[::3]] == [True, True, False]
    # Lower than the pick on average, clearly lower than the starting reference everywhere, but clearly lower than the
    # pick on one station only.
    assert cli.fill(_cell((4, 4, 4), (5, 5, 5), (3, 3, 3), (2, 2, 2), (1, 2.25, 2.25)))[0] == 4


# Yesterday wins an exact tie against the last value. A candidate with exactly the same average doesn't replace.
def test_ties_keep_the_simpler_forecast() -> None:
    worse = (9.0, 9.0)
    assert cli.fill(_cell((4, 4), (4, 4), worse, worse, worse))[0] == 1
    assert cli.fill(_cell((4, 4), (3, 4), worse, worse, worse))[0] == 2
    assert cli.fill(_cell((4, 4), (5, 5), (3, 5), worse, worse))[0] == 1


# No support without a usable interval: an upper end of exactly zero, a constant difference, or under 14 days.
def test_an_unusable_interval_never_supports() -> None:
    base = _loss(4.0)
    touching = base.copy()
    touching.iloc[:4] -= 3.0
    delta, low, high, note = cli.interval(touching, base)
    assert delta < 0 and low < 0 and high == 0 and note == ""
    cell = {number: {"S0": base + 1, "S1": base + 1} for number in range(1, 6)}
    cell[1] = {"S0": base, "S1": base}
    cell[3] = {"S0": touching, "S1": touching}
    assert cli.fill(cell)[0] == 1

    assert cli.interval(base - 0.1, base)[3] == "constant difference"
    # Thirteen days are too few, fourteen are enough.
    for days, note, pick in ((13, "shorter than 14 days", 1), (14, "", 3)):
        window = ORIGINS[:4 * days]
        cell = {n: {"S0": _loss(3 if n == 3 else 4, n, window)} for n in range(1, 6)}
        assert cli.interval(cell[3]["S0"], cell[1]["S0"])[3] == note
        assert cli.fill(cell)[0] == pick


# Levels per candidate, clearly separated: the full recipe wins on weather, plain Chronos-2 in the halls.
def _level(group: str, number: int, days: int, h: int) -> float:
    levels = {"weather": (4, 5, 3, 2, 1), "halls": (4, 5, 2, 3, 3)}[group]
    return levels[number - 1] + (0 if number < 3 else 0.01 * (28 - days)) + 0.001 * h


# A made-up onboarding map with its runs, as the input check returns them. One row per sensor, recipe, length and prefix.
class World:
    def __init__(self, root: Path, task_set: str = "october", halls: tuple = HALLS, level=_level,
                 windows: dict | None = None, coverage: float = 0.8) -> None:
        self.root, self.task_set = root, task_set
        self.metrics, self.sources, cells, pairing = [], {}, [], {}
        for group, sensors in (("weather", STATIONS), ("halls", halls)):
            for i, sensor in enumerate(sensors):
                origins = (windows or {}).get(sensor, ORIGINS)
                pairing[sensor] = {"paired": [o.isoformat() for o in origins]}
                done = set()
                for days in DAYS:
                    for number, (model, source_days) in enumerate(cli.candidates(group, days), 1):
                        run = f"run_{model}"
                        self.sources[run] = {"model": model, "hashes": {"run.json": model}}
                        for h in (4, 24, 96):
                            if (model, source_days, h) in done:
                                continue
                            done.add((model, source_days, h))
                            loss = _loss(level(group, number, days, h) + 0.125 * i, number, origins)
                            self.metrics.append(pd.DataFrame({
                                "sensor": sensor, "model": model, "context": f"{source_days}d", "origin": origins,
                                "horizon_steps": h, "status": "ok", "MASE": loss.to_numpy()}))
                            cells.append({
                                "group": group, "sensor": sensor, "model": model, "days": source_days,
                                "horizon_steps": h, "MASE": loss.mean(), "COV80": coverage,
                                "run_id": run, "n_origins": len(origins), "n_fallback": 0})
        self.metrics = pd.concat(self.metrics, ignore_index=True)
        for model, frame in self.metrics.groupby("model"):
            self.sources[f"run_{model}"]["counts"] = dict.fromkeys(frame.sensor.unique(), {})
        self.sources["run_tirex"] = {"model": "tirex", "hashes": {"run.json": "tirex"}}
        self.report = {"task_set": task_set, "pairing": pairing, "inputs": json.loads(json.dumps(self.sources))}
        self.map = root / f"map_{task_set}"
        self.save(pd.DataFrame(cells))

    # The report binds the table by its hash.
    def save(self, cells: pd.DataFrame) -> None:
        self.map.mkdir(parents=True, exist_ok=True)
        self.cells = cells
        cells.to_csv(self.map / "map.csv", index=False)
        self.report["outputs"] = {"map.csv": hashlib.sha256((self.map / "map.csv").read_bytes()).hexdigest()}
        (self.map / "report.json").write_text(json.dumps(self.report))

    # A cell the map couldn't score, as it reports a failed or missing forecast.
    def blank(self, model: str, days: int, sensor: str) -> None:
        cells = self.cells
        row = (cells.model == model) & (cells.days == days) & (cells.sensor == sensor)
        self.save(cells.assign(MASE=cells.MASE.mask(row)))

    # Runs the command with the made-up runs. Returns the new folder.
    def run(self, command: str, *extra: str) -> Path:
        out = self.root / "out"
        before = set(out.iterdir()) if out.exists() else set()
        argv = ["rule_report", command, "--map", str(self.map), "--results", "results", "--snapshot", "snapshot",
                "--out", str(out), *extra]
        if command == "score":
            (self.root / "outages.json").write_text("{}")
            argv += ["--outages", str(self.root / "outages.json")]
        with patch.object(sys, "argv", argv), patch.object(cli, "load_inputs", autospec=True) as load:
            load.side_effect = lambda runs, *rest: (
                {}, self.metrics, None, {run.name: self.sources[run.name] for run in runs})
            cli.main()
        self.loaded = [run.name for run in load.call_args.args[0]]
        folder, = set(out.iterdir()) - before
        return folder


def _hash(folder: Path) -> str:
    return hashlib.sha256((folder / "report.json").read_bytes()).hexdigest()


# The whole table from a map: the picks, the grid sizes, and the same bytes from reversed rows.
def test_build_writes_the_full_table_and_repeats(tmp_path: Path) -> None:
    world = World(tmp_path)
    a = world.run("build")
    rule = pd.read_csv(a / "rule.csv")
    assert len(rule) == 54 and not rule.duplicated(["group", "days", "horizon_steps"]).any()
    assert set(rule[rule.group == "weather"].model) == {"chronos2+stations"}
    assert set(rule[rule.group == "halls"].model) == {"chronos2"}
    row = rule.query("group == 'weather' and days == 14 and horizon_steps == 24").iloc[0]
    assert row.MASE == pytest.approx(1 + 0.14 + 0.024 + 0.125) and row.yesterday == pytest.approx(4 + 0.024 + 0.125)
    sources = pd.read_csv(a / "sources.csv")
    assert len(pd.read_csv(a / "trace.csv")) == 405 and len(sources) == 675
    full = sources[(sources.group == "halls") & (sources.candidate == 5)]
    assert set(full[full.days < 28].model) == {LONG} and set(full[full.days == 28].model) == {RECENT}
    assert "run_tirex" not in world.loaded and len(world.loaded) == 8

    world.metrics = world.metrics.iloc[::-1]
    world.save(world.cells.iloc[::-1])
    b = world.run("build")
    for name in ("rule.csv", "trace.csv", "sources.csv", "summary.md"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


# A build stops before it writes anything when its evidence is incomplete or was changed.
@pytest.mark.parametrize("case, message", [
    ("map edited", "MAP HASH"), ("map differs from its runs", "DOES NOT MATCH ITS RUNS"),
    ("run changed", "DIFFERS FROM THE MAP"), ("candidate missing", "INCOMPLETE"), ("forecast failed", "INCOMPLETE"),
    ("recent mask lacks an origin", "INCOMPLETE"), ("hall missing", "OCTOBER SENSORS"), ("january map", "NEED THE october MAP"),
])
def test_build_refuses_incomplete_or_changed_evidence(tmp_path: Path, case: str, message: str) -> None:
    world = World(tmp_path, task_set="january" if case == "january map" else "october",
                  halls=HALLS[:1] if case == "hall missing" else HALLS)
    m = world.metrics
    if case == "map edited":
        (world.map / "map.csv").write_text((world.map / "map.csv").read_text().replace("0.8", "0.9"))
    elif case == "map differs from its runs":
        world.save(world.cells.assign(MASE=world.cells.MASE + 0.001))
    elif case == "run changed":
        world.sources["run_chronos2"] = {"model": "chronos2", "hashes": {"run.json": "other"}}
    elif case == "candidate missing":
        world.metrics = m[~((m.model == "chronos2+sun") & (m.context == "3d") & (m.sensor == STATIONS[0]))]
    elif case == "forecast failed":
        one = (m.model == "chronos2") & (m.context == "7d") & (m.origin == ORIGINS[5]) & (m.sensor == HALLS[0])
        m.loc[one, ["status", "MASE"]] = "failed", np.nan
        world.blank("chronos2", 7, HALLS[0])
    elif case == "recent mask lacks an origin":
        world.metrics = m[~((m.model == RECENT) & (m.origin == ORIGINS[5]) & (m.sensor == HALLS[0]))]
        world.blank(RECENT, 28, HALLS[0])
    with pytest.raises(ValueError, match=message):
        world.run("build")
    assert not (tmp_path / "out").exists()


# The coverage label is a plain average over the sensors. It never changes a pick.
def test_the_coverage_label_follows_the_pick(tmp_path: Path) -> None:
    world = World(tmp_path, windows={STATIONS[0]: ORIGINS[:4 * 14]})
    baseline = pd.read_csv(world.run("build") / "rule.csv")
    cells = world.cells.copy()
    weather = (cells.model == "chronos2+stations")
    cells.loc[(cells.model == "chronos2") & (cells.group == "weather"), "COV80"] = 0.1
    cells.loc[(cells.model == "chronos2") & (cells.group == "halls") & (cells.days == 1), "COV80"] = 0.7
    # Averages of 0.6999 over sensors, but above 0.70 when weighted by origins.
    at_two = weather & (cells.days == 2)
    cells.loc[at_two, "COV80"] = 0.7599
    cells.loc[at_two & (cells.sensor == STATIONS[0]), "COV80"] = 0.5799
    world.save(cells)
    rule = pd.read_csv(world.run("build") / "rule.csv")
    pd.testing.assert_series_equal(rule.model, baseline.model)
    picked = rule[rule.group == "weather"].set_index("days")
    assert set(rule[(rule.group == "halls") & (rule.days == 1)].forecast) == {"point forecast and band"}
    assert set(picked.loc[2, "forecast"]) == {"point forecast only, band too narrow"}
    assert picked.loc[2, "coverage"].iloc[0] == pytest.approx(0.6999)
    assert picked.loc[2, "lowest_coverage"].iloc[0] == pytest.approx(0.5799)

    simple = World(tmp_path / "simple", level=lambda group, number, days, h: 1.0 if number == 2 else 5.0)
    rule = pd.read_csv(simple.run("build") / "rule.csv")
    assert set(rule.model) == {"ag_naive"} and rule.coverage.isna().all()
    assert set(rule.forecast) == {"point forecast only, no band"}


# One sensor alone gives the interval of the existing block bootstrap. Two sensors share the drawn days.
def test_shared_draws_match_the_block_bootstrap() -> None:
    rng = np.random.default_rng(1)
    late = pd.date_range("2026-08-26", periods=4 * 20, freq="6h")
    a = pd.Series(rng.normal(size=len(ORIGINS)), index=ORIGINS).drop(ORIGINS[40:60])
    b = pd.Series(rng.normal(size=len(late)), index=late)
    draws = cli.Draws({"A": a.index})
    low, high = np.quantile(draws.means(a), [0.025, 0.975])
    assert (a.mean(), low, high) == pytest.approx(block_bootstrap(a))

    # Both sensors use one calendar and the same drawn days, so a draw without B's days has no mean for B.
    both = cli.Draws({"A": ORIGINS, "B": late})
    assert (str(both.calendar[0]), str(both.calendar[-1])) == ("2026-08-06", "2026-09-14")
    assert both.weights.shape == (2000, 40) and (both.weights.sum(axis=1) == 40).all()
    without = both.weights[:, both.calendar >= late[0].date()].sum(axis=1) == 0
    assert without.any() and (np.isnan(both.means(b)) == without).all()


# A draw without a single origin of a required sensor makes the interval unavailable. Nothing is drawn again.
def test_an_empty_draw_invalidates_the_interval() -> None:
    long = pd.date_range("2026-10-01", periods=4 * 94, freq="6h")
    draws = cli.Draws({"A": long, "B": long[-4 * 14:]})
    values = draws.means(_loss(1.0, 0.5, long[-4 * 14:]))
    assert np.isnan(values).any()
    assert cli.shared_interval(values, "") == (None, None, "a draw has no origin of a required sensor")
    low, high, note = cli.shared_interval(draws.means(_loss(1.0, 0.0, long) + np.arange(len(long))), "")
    assert low < high and note == ""


# Builds the October table and scores it. The rule is the stations recipe on weather and plain Chronos-2 in the halls.
def _scored(tmp_path: Path, level=_level, **options) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    october = World(tmp_path / "october").run("build")
    january = World(tmp_path / "january", task_set="january", level=level, **options)
    folder = january.run("score", "--rule", str(october), "--rule-sha256", _hash(october))
    return (pd.read_csv(folder / "cells.csv"), pd.read_csv(folder / "totals.csv"),
            json.loads((folder / "report.json").read_text()))


# In January the stations recipe is 0.5 worse than plain Chronos-2, the halls keep their order.
def _worse(group: str, number: int, days: int, h: int) -> float:
    return {"weather": (4, 5, 3, 3.2, 3.5), "halls": (4, 5, 2, 3, 3)}[group][number - 1]


# Regret, the advantage over both baselines and what is left of it, calculated by hand.
def test_score_by_hand(tmp_path: Path) -> None:
    cells, totals, report = _scored(tmp_path, level=_worse)
    weather, halls = cells[cells.group == "weather"], cells[cells.group == "halls"]
    assert weather.regret.to_numpy() == pytest.approx(0.5) and (halls.regret == 0).all()
    assert set(weather.best_model) == {"chronos2"} and set(weather.judgement) == {"worse than the best"}
    assert set(halls.judgement) == {"best"}
    assert report["regret"]["all"] == pytest.approx(0.25)
    assert report["share"] == {"best": 27, "compatible": 0, "unavailable": 0, "low": 0.5, "high": 0.5}

    row = totals[(totals.baseline == "chronos2") & (totals.cells == "all")].iloc[0]
    assert row.difference == pytest.approx(0.25) and row.ci_low <= row.difference <= row.ci_high
    # October: 1 against 3 on weather, equal in the halls, so an advantage of 1. January: a loss of 0.25.
    assert row.october_advantage == pytest.approx(1.0) and row.january_advantage == pytest.approx(-0.25)
    assert row.selection_optimism == pytest.approx(1.25)
    yesterday = totals[(totals.baseline == "ag_snaive96") & (totals.cells == "below 7 days")].iloc[0]
    assert yesterday.n_cells == 30 and yesterday.difference == pytest.approx((3.5 + 2) / 2 - 4)
    assert report["claim_S"]["verdict"] == "not confirmed"


# Claim S needs "not higher" over all cells but "lower" over the short ones. Equality decides them differently.
def test_claim_s_at_equality(tmp_path: Path) -> None:
    def equal(group: str, number: int, days: int, h: int) -> float:
        return {1: 4.0, 2: 5.0}.get(number, 3.0)
    _, _, report = _scored(tmp_path, level=equal)
    assert report["claim_S"] == {"all": True, "below 7 days": False, "verdict": "not confirmed", "note": ""}

    def better(group: str, number: int, days: int, h: int) -> float:
        return 2.5 if number == 5 and days == 1 else equal(group, number, days, h)
    assert _scored(tmp_path / "better", level=better)[2]["claim_S"]["verdict"] == "confirmed"


# An exact tie for the best goes to the simpler candidate, and the tied pick still counts as best.
def test_hindsight_ties_follow_the_candidate_order(tmp_path: Path) -> None:
    def tied(group: str, number: int, days: int, h: int) -> float:
        return {1: 2.0, 2: 5.0, 5: 2.0}.get(number, 3.0)
    cells, _, _ = _scored(tmp_path, level=tied)
    weather = cells[cells.group == "weather"]
    assert set(weather.model) == {"chronos2+stations"} and (weather.regret == 0).all()
    assert set(weather.best_model) == {"ag_snaive96"} and set(weather.judgement) == {"best"}


# One hall is scored and marked. Without halls, or with one unscorable cell, the claim stays incomplete.
@pytest.mark.parametrize("case, verdict, scorable", [
    ("one hall", "confirmed", 54), ("no hall", "not confirmed (incomplete)", 27),
    ("missing cell", "not confirmed (incomplete)", 51), ("omitted hall", "not confirmed (incomplete)", 27),
])
def test_missing_halls_and_cells(tmp_path: Path, case: str, verdict: str, scorable: int) -> None:
    october = World(tmp_path / "october").run("build")
    january = World(tmp_path / "january", task_set="january",
                    halls={"one hall": HALLS[1:], "no hall": ()}.get(case, HALLS))
    if case == "omitted hall":
        del january.report["pairing"][HALLS[0]]
        january.save(january.cells[january.cells.sensor != HALLS[0]])
    if case == "missing cell":
        rows = (january.metrics.model == "chronos2") & (january.metrics.context == "3d")
        first = rows & (january.metrics.sensor == HALLS[0]) & (january.metrics.origin == ORIGINS[0])
        january.metrics.loc[first, ["status", "MASE"]] = "failed", np.nan
        january.blank("chronos2", 3, HALLS[0])
    folder = january.run("score", "--rule", str(october), "--rule-sha256", _hash(october))
    report = json.loads((folder / "report.json").read_text())
    totals = pd.read_csv(folder / "totals.csv")
    assert report["claim_S"]["verdict"] == verdict
    assert (totals[totals.cells == "all"].n_scorable == scorable).all()
    if case == "one hall":
        assert "EISHALLE" in report["claim_S"]["note"] and totals.difference.notna().all()
        # October is compared on the remaining hall alone.
        hall = pd.read_csv(folder / "cells.csv").query("group == 'halls' and days == 28 and horizon_steps == 4").iloc[0]
        assert hall.october_MASE == pytest.approx(2 + 0.004 + 0.125)
    else:
        assert totals[totals.cells == "all"].difference.isna().all()
        assert totals.partial_difference.notna().all()
        unavailable = 54 - scorable
        assert report["share"]["unavailable"] == unavailable
        assert report["share"]["high"] - report["share"]["low"] == pytest.approx(unavailable / 54)


# A hall present in the verified run remains required even if its entire map entry disappeared.
def test_eligible_hall_survives_map_omission(tmp_path: Path) -> None:
    snapshot = tmp_path / "sensbee-2027-01-04"
    times = pd.date_range("2026-11-20", "2027-01-04", freq="15min", inclusive="left")
    values = np.arange(len(times)) + 1
    raw = pd.DataFrame({"created_at": times, "temperature": values, "visitors_total": values})
    digest = write_raw_csv(raw, snapshot / "raw.csv.gz")
    sensors = {s: {"file": "raw.csv.gz", "sha256": digest} for s in STATIONS + HALLS}
    (snapshot / "manifest.json").write_text(json.dumps(
        {"snapshot_id": snapshot.name, "until": "2027-01-04T00:00:00", "sensors": sensors}))
    outages = tmp_path / "outages.json"
    outages.write_text(json.dumps({"snapshot_id": snapshot.name, "outages": []}))
    roster, _ = tasks.task_set("january", snapshot, outages)
    assert set(roster) == set(sensors)
    params = {"library": "autogluon.timeseries", "model": "Naive", "point_only": False,
              "hyperparameters": {"max_ts_length": None, "use_fallback_model": False}}
    code = {"repo": "sensbee_nvp", "commit": "a" * 40, "dirty": False}
    with patch.object(runner, "git_state", autospec=True, return_value=code):
        run = runner.run(runner.naive_forecaster, "ag_naive", snapshot, tmp_path, tasks=roster, context_days=(28,),
                         task_set="january", outages=outages, model_params=params)
    hashes = {f: sha256_file(run / f) for f in ("run.json", "metrics.csv", "origins.csv", "forecasts.csv.gz")}
    world = World(tmp_path, "january", halls=HALLS[1:])
    world.report["inputs"] = {run.name: {"model": "ag_naive", "hashes": hashes}}
    world.report["pairing"] = {s: {"paired": []} for s in world.report["pairing"]}
    world.save(world.cells)
    rows, _, _ = cli.collect(world.map, tmp_path, snapshot, "january", outages)
    missing = rows[rows.sensor == HALLS[0]]
    assert len(missing) == 27 * 5 and missing.MASE.isna().all() and missing.problem.ne("").all()


# A short hall window invalidates comparisons involving halls, without censoring the weather cells.
def test_short_hall_keeps_weather_intervals(tmp_path: Path) -> None:
    def levels(group: str, number: int, days: int, h: int) -> float:
        return 1.0 if group == "halls" and number == 5 else _worse(group, number, days, h)

    cells, totals, report = _scored(tmp_path, level=levels, windows={HALLS[0]: ORIGINS[:4 * 13]})
    weather = cells[cells.group == "weather"]
    assert set(weather.judgement) == {"worse than the best"} and (weather.ci_low > 0).all()
    assert cells.loc[cells.group == "halls", "interval_note"].str.contains(HALLS[0], na=False).all()
    assert totals.interval_note.str.contains(HALLS[0], na=False).all()
    assert report["share"]["unavailable"] == 27


# Simple forecasts use only their points even when the map has measured the reference bands.
def test_simple_pick_has_no_scored_band(tmp_path: Path) -> None:
    def levels(group: str, number: int, days: int, h: int) -> float:
        return 1.0 if number == {4: 1, 24: 2, 96: 3}[h] else 5.0

    october = World(tmp_path / "october", level=levels).run("build")
    january = World(tmp_path / "january", task_set="january")
    folder = january.run("score", "--rule", str(october), "--rule-sha256", _hash(october))
    sources = pd.read_csv(folder / "sources.csv")
    assert sources.loc[sources.candidate < 3, "COV80"].eq(0.8).all()
    cells = pd.read_csv(folder / "cells.csv")
    assert set(cells.pick) == {1, 2, 3} and cells.loc[cells.pick < 3, "coverage"].isna().all()
    assert cells.loc[cells.pick == 3, "coverage"].to_numpy() == pytest.approx(0.8)


# Even a map with no common origins must leave the complete grid and an explicit incomplete verdict.
def test_no_scorable_origins(tmp_path: Path) -> None:
    october = World(tmp_path / "october").run("build")
    january = World(tmp_path / "january", task_set="january")
    january.report["pairing"] = {s: {"paired": []} for s in january.report["pairing"]}
    january.save(january.cells.assign(MASE=np.nan, COV80=np.nan, n_origins=0))
    folder = january.run("score", "--rule", str(october), "--rule-sha256", _hash(october))
    cells, totals = pd.read_csv(folder / "cells.csv"), pd.read_csv(folder / "totals.csv")
    report = json.loads((folder / "report.json").read_text())
    assert len(cells) == 54 and cells.judgement.eq("unavailable").all()
    assert len(totals) == 4 and totals.n_scorable.eq(0).all() and totals.partial_difference.isna().all()
    assert report["claim_S"]["verdict"] == "not confirmed (incomplete)"
    assert report["share"] == {"best": 0, "compatible": 0, "unavailable": 54, "low": 0, "high": 1}


# Only the approved table can be scored, and never on October.
def test_score_takes_only_the_approved_table(tmp_path: Path) -> None:
    october = World(tmp_path / "october")
    rule = october.run("build")
    approved = _hash(rule)
    january = World(tmp_path / "january", task_set="january")
    with pytest.raises(ValueError, match="NOT THE APPROVED RULE"):
        january.run("score", "--rule", str(rule), "--rule-sha256", "0" * 64)
    with pytest.raises(ValueError, match="NEED THE january MAP"):
        october.run("score", "--rule", str(rule), "--rule-sha256", approved)
    text = (rule / "rule.csv").read_text()
    (rule / "rule.csv").write_text(text.replace("chronos2+stations", "chronos2+sun", 1))
    with pytest.raises(ValueError, match="RULE FILES CHANGED"):
        january.run("score", "--rule", str(rule), "--rule-sha256", approved)
    assert not (tmp_path / "january" / "out").exists()
