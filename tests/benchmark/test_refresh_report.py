# Scheduled reads from synthetic forecasts. No real snapshots, model weights or network.
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from benchmark import runner, tasks
from benchmark.metrics import window_metrics
from benchmark.models import CHRONOS2
from benchmark.report import block_bootstrap
from benchmark.snapshot import sha256_file, write_raw_csv
from scripts import refresh_report as cli

C, Y = "chronos2", "ag_snaive96"
START = pd.Timestamp("2026-03-15")


# Each row represents a whole scheduled issue, including rows suppressed by the original calendar.
def _issues(errors: np.ndarray, scale: float = 2.0) -> cli.Issues:
    point = np.array(errors, dtype=float, ndmin=2)
    return cli.Issues(np.full(len(point), "ok", dtype=object), np.full(len(point), scale, dtype=float),
                      np.zeros_like(point), point - 1, point, point + 1)


# Test forecasts end inside the period unless a boundary is supplied explicitly.
def _phases(own: cli.Issues, h: int = 4, refresh: int = 6, other: cli.Issues | None = None,
            end: pd.Timestamp | None = None, opened: np.ndarray | None = None) -> list:
    origins = pd.date_range(START, periods=len(own.status), freq="6h")
    if opened is None:
        opened = np.ones_like(own.y, dtype=bool)
    pair = {C: own, Y: other or _issues(np.full_like(own.y, 3.0))}
    return [cli.phase(origins, end or origins[-1] + pd.Timedelta("2d"), pair, opened, h, refresh, p)
            for p in range(refresh // 6)]


# Errors 1, 2, ..., 96. At age a the mean over H steps, scaled by 2, is (a + (H+1)/2)/2.
def test_hand_calculated_refresh_grid() -> None:
    own = _issues(np.tile(np.arange(1, 97), (4, 1)))
    for h, hours, ages, expected in [(4, 6, 24, 7), (4, 12, 48, 13), (4, 18, 72, 19), (4, 24, 93, 24.25),
                                      (24, 6, 24, 12), (24, 12, 48, 18), (24, 18, 72, 24)]:
        rows = cli.summarize(_phases(own, h, hours), 1)
        assert rows.loc[-1, "chronos2_error"] == expected
        assert rows.loc[-1, "chronos2_available"] == 4 * ages
        assert rows.loc[-1, "chronos2_unavailable"] == 4 * (hours * 4 - ages)
        assert rows.loc[0, "chronos2_error"] == (1.25 if h == 4 else 6.25)


# [2,4,6,8]/2 averages 2.5. Two slots later it is [6,8,10,12]/2, still on this issue's scale.
def test_requested_window_uses_issue_scale() -> None:
    own = _issues(np.arange(2, 194, 2))
    rows = cli.summarize(_phases(own), 1)
    assert rows.loc[0, "chronos2_error"] == 2.5
    assert rows.loc[2, "chronos2_error"] == 4.5


# Pin the four synthetic files independently of the reporting code.
def _pin(run: Path) -> str:
    files = {f.name: sha256_file(f) for f in run.iterdir()}
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# A last-value median with a different value at every level, so a mix-up of the stored deciles is visible.
def _banded(contexts: list[pd.Series], horizon: int, levels: tuple[float, ...], seed: int) -> tuple:
    quantiles, status = runner.naive_forecaster(contexts, horizon, levels, seed)
    return quantiles + 10 * (np.array(levels) - 0.5), status


# Generate two tiny, full-format runs from fake data. The hall is structurally absent in the later test.
def _archives(root: Path, monkeypatch: pytest.MonkeyPatch, later: bool = False,
              contexts: tuple[int, ...] = (7, 28)) -> tuple:
    snapshot = root / "snapshot"
    period = "january" if later else "october"
    cutoff = "2027-01-04" if later else "2026-10-01"
    times = pd.date_range("2026-08-01", "2026-10-03" if later else cutoff, freq="15min", inclusive="left")
    raw = pd.DataFrame({"created_at": times, "temperature": np.arange(len(times)),
                        "visitors_total": 0 if later else np.where(times.hour < 12, times.day, 0)})
    digest = write_raw_csv(raw, snapshot / "raw/W.csv.gz")
    roster = {"W": tasks.SensorTask("temperature", "AVG", "regular", "2026-09-29", "2026-10-01"),
              "V": tasks.SensorTask("visitors_total", "MAX", "visitors", "2026-09-29", "2026-10-01")}
    monkeypatch.setattr(tasks, "TASKS", roster)
    manifest = {"snapshot_id": "sensbee-" + cutoff, "until": cutoff + "T00:00:00",
                "sensors": {s: {"file": "raw/W.csv.gz", "sha256": digest} for s in roster}}
    (snapshot / "manifest.json").write_text(json.dumps(manifest))
    outages = None
    if later:
        outages = root / "outages.json"
        outages.write_text(json.dumps({"snapshot_id": manifest["snapshot_id"], "outages": []}))
    active, _ = tasks.task_set(period, snapshot, outages)
    params = {C: {"model_id": CHRONOS2[0], "revision": CHRONOS2[1], "point_only": False,
                  "cross_learning": False, "library": "chronos-forecasting", "dtype": "float32",
                  "device": "cpu", "context_length": 8192, "batch_size": 256, "torch_threads": 5},
              Y: {"library": "autogluon.timeseries", "model": "SeasonalNaive", "point_only": False,
                  "hyperparameters": {"seasonal_period": 96, "max_ts_length": None, "use_fallback_model": False}}}
    code = {"dirty": False, "commit": "a" * 40, "repo": "sensbee_nvp"}
    runs = []
    with patch.object(runner, "git_state", autospec=True, return_value=code):
        for model, forecaster in [(C, _banded), (Y, runner.seasonal_naive_forecaster(96))]:
            run = runner.run(forecaster, model, snapshot, root, tasks=active, context_days=contexts, run_id=model,
                             model_params=params[model], task_set=period, outages=outages)
            if not later:
                path = run / "run.json"
                record = json.loads(path.read_text())
                for key in ("task_set", "validity_context_days", "origin_stride", "trained", "pooled", "covariates"):
                    del record[key]
                path.write_text(json.dumps(record))
            runs.append(run)
    if not later:
        monkeypatch.setattr(cli, "OCTOBER", {run.name: _pin(run) for run in runs})
    return runs, snapshot, period, outages


# Include the original calendar and target validation as well as the independent October file locks.
def test_verified_reader_and_source_rejections(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs, snapshot, period, outages = _archives(tmp_path, monkeypatch)
    inputs, record = cli.read_inputs(runs, snapshot, period, outages)
    origins, _, pair, opened = inputs["V"]
    assert len(origins) == 5 and pair[C].median.shape == (5, 96)
    assert opened[0].sum() == 48 and opened[0, 0] and not opened[0, 48]
    assert record["sources"][C]["hashes"]["origins.csv"] == sha256_file(runs[0] / "origins.csv")
    stored = pd.read_csv(runs[0] / "forecasts.csv.gz", float_precision="round_trip")
    stored = stored[(stored.sensor == "V") & (stored.context == "28d")].sort_values(["origin", "step"])
    for name, column in (("low", "q0.1"), ("median", "q0.5"), ("high", "q0.9")):
        assert getattr(pair[C], name).ravel().tolist() == stored[column].tolist()
    assert (pair[C].low < pair[C].median).all() and (pair[C].median < pair[C].high).all()
    with pytest.raises(ValueError, match="DUPLICATE"):
        cli.read_inputs([runs[0], runs[0]], snapshot, period, outages)
    path = runs[0] / "run.json"
    original = path.read_text()
    path.write_text(original + "\n")
    with pytest.raises(ValueError, match="OCTOBER SOURCE"):
        cli.read_inputs(runs, snapshot, period, outages)
    path.write_text(original)
    forecast = runs[0] / "forecasts.csv.gz"
    saved = forecast.read_bytes()
    steps = pd.read_csv(forecast, float_precision="round_trip")
    for column, message in [("step", "DUPLICATE STEP"), ("timestamp", "TIMESTAMP"), ("y", "TARGET")]:
        broken = steps.copy()
        broken.loc[0, column] = broken.loc[1, column]
        record = json.loads(original)
        record["forecasts_sha256"] = write_raw_csv(broken, forecast)
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError, match=message):
            cli.read_inputs(runs, snapshot, period, outages)
    forecast.write_bytes(saved)
    path.write_text(original)
    metrics = runs[0] / "metrics.csv"
    frame = pd.read_csv(metrics, float_precision="round_trip")
    frame.loc[0, "scale"] += 1
    frame.to_csv(metrics, index=False)
    with pytest.raises(ValueError, match="SCALE MISMATCH"):
        cli.read_inputs(runs, snapshot, period, outages)


# The later outage bytes are mandatory even for an empty inventory. The closed hall has no test window.
def test_later_inputs_keep_outages_and_absences(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs, snapshot, period, outages = _archives(tmp_path, monkeypatch, later=True)
    out = tmp_path / "later"
    _run((runs, snapshot, period, outages), out)
    record = json.loads((out / "conditions.txt").read_text())
    assert set(record["tasks"]) == {"W"} and record["notes"]["V"]["status"] == "not reopened"
    assert record["sources"][C]["outages"]["sha256"] == sha256_file(outages)
    rows = pd.read_csv(out / "refresh.csv")
    assert rows.task_set.eq("january").all() and set(rows.group) == {"weather"}
    assert rows.chronos2_skipped_target_gap.max() > 0
    with pytest.raises(ValueError, match="REQUIRES AN OUTAGE"):
        cli.read_inputs(runs, snapshot, period, None)
    outages.write_text(outages.read_text() + "\n")
    with pytest.raises(ValueError, match="OUTAGE FILE DOES NOT MATCH"):
        cli.read_inputs(runs, snapshot, period, outages)


# Both inputs may be valid benchmark runs and still fail to supply the required comparison.
def test_wrong_recipe_or_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    short = _archives(tmp_path / "short", monkeypatch, contexts=(7,))
    with pytest.raises(ValueError, match="REQUIRE ONE 28D"):
        cli.read_inputs(*short)
    args = _archives(tmp_path / "wrong", monkeypatch)
    run = args[0][0]
    path = run / "run.json"
    model = json.loads(path.read_text())
    model.update(model="ag_naive", model_params={"library": "autogluon.timeseries", "model": "Naive",
                 "point_only": False, "hyperparameters": {"max_ts_length": None, "use_fallback_model": False}})
    path.write_text(json.dumps(model))
    cli.OCTOBER[run.name] = _pin(run)
    with pytest.raises(ValueError, match="REQUIRE ONE 28D"):
        cli.read_inputs(*args)


# Suppressing the first and fourth issues must not move any surviving issue across phases.
def test_refresh_phases_precede_filtering() -> None:
    own = _issues(np.repeat(np.arange(2, 14, 2)[:, None], 96, axis=1))
    own.status[[0, 3]] = ["recent_gap", "excluded"]
    even, odd = _phases(own, refresh=12)
    assert cli.summarize([even], 1).loc[0, "chronos2_error"] == 4  # (3+5)/2
    assert cli.summarize([odd], 1).loc[0, "chronos2_error"] == 4   # (2+6)/2
    assert even.counts["chronos2_skipped_issues"][0] == odd.counts["chronos2_skipped_issues"][0] == 1
    assert list(even.difference.index.hour) == [0, 12, 0]


# The first 18 h offset visits 00, 18, 12, 06 UTC, also across the Berlin clock change.
def test_eighteen_hour_schedule_rotates() -> None:
    phases = _phases(_issues(np.ones((80, 96))), refresh=18)
    for offset, part in enumerate(phases):
        assert part.difference.index.equals(pd.date_range(START, periods=80, freq="6h")[offset::3])
    assert list(phases[0].difference.index.hour[:4]) == [0, 18, 12, 6]


# Even if the previous 96 steps cover the whole request, an ineligible refresh has no answer.
def test_no_substitution_after_missing_issue() -> None:
    own = _issues(np.ones((3, 96)))
    own.status[1] = "low_coverage"
    rows = cli.summarize(_phases(own), 1)
    assert rows.loc[0, "chronos2_skipped"] == rows.loc[23, "chronos2_skipped"] == 1
    assert rows.loc[-1, "chronos2_available"] == rows.loc[-1, "paired_scored"] == 48
    assert rows.loc[-1, "ag_snaive96_available"] == 72
    assert rows.loc[-1, "chronos2_availability"] == pytest.approx(2/3)
    assert rows.loc[-1, "chronos2_given_issue"] == 1


# A request ending on step 96 fits. An additional step cannot be silently dropped.
def test_horizon_boundary_and_no_truncation() -> None:
    own = _issues(np.tile(np.arange(1, 97), (4, 1)))
    rows = cli.summarize(_phases(own, refresh=24), 1)
    assert rows.loc[92, "chronos2_error"] == 47.25
    assert rows.loc[93:, "chronos2_unavailable"].tolist() == [4, 4, 4]
    assert rows.loc[93:, "chronos2_error"].isna().all()
    assert rows.loc[95, "chronos2_availability"] == 0
    assert rows.loc[95, "comparison"] == "unscorable"


# Only the final issue ends at the cutoff. The same three ages on the other issues are unavailable.
def test_observational_boundary_precedes_availability() -> None:
    own = _issues(np.ones((4, 96)))
    parts = _phases(own, refresh=24, end=START + pd.Timedelta("42h"))
    rows = cli.summarize(parts, 1)
    assert rows.loc[92, "chronos2_available"] == 4
    assert rows.loc[93, "censored"] == 1 and rows.loc[93, "chronos2_unavailable"] == 3
    assert rows.loc[-1, "censored"] == 3 and rows.loc[-1, "chronos2_unavailable"] == 9
    assert rows.loc[-1, "chronos2_availability"] == (3 * 93/96 + 1)/4
    own.status[-1] = "target_gap"
    tail = cli.summarize(_phases(own, refresh=24, end=START + pd.Timedelta("42h")), 1)
    assert tail.loc[93, "censored"] == 1 and tail.loc[93, "chronos2_skipped"] == 0


# Issue counts occur once per policy. The 96 affected ages stay in request units.
def test_request_and_issue_counts_reconcile() -> None:
    own = _issues(np.ones((8, 96)))
    own.status[:3] = ["excluded", "failed", "fallback"]
    rows = cli.summarize(_phases(own, refresh=24, end=START + pd.Timedelta("66h")), 1)
    total = rows.loc[-1]
    assert total.scheduled_issues == 8 and total.chronos2_eligible_issues == 7
    assert total.chronos2_skipped_issues == total.chronos2_failed_issues == total.chronos2_fallback_issues == 1
    assert total.chronos2_skipped == total.chronos2_failed == 96
    assert total.scheduled_requests == 768 and total.observable_requests == 765
    for model in (C, Y):
        assert (rows[model + "_available"] + rows[model + "_unavailable"]).equals(rows[model + "_usable_requests"])
        assert (rows[[model + "_" + name for name in ("skipped", "failed", "unavailable", "available")]]
                .sum(axis=1) + rows.censored).equals(rows.scheduled_requests)
    assert rows.loc[0:, "scheduled_issues"].isna().all()


# A missing outcome affects only the requests containing it. An invalid scale never changes availability.
def test_missing_outcome_and_scale_are_separate() -> None:
    own, other = _issues(np.ones((4, 96))), _issues(np.ones((4, 96)))
    for run in (own, other):
        run.y[[0, 1], 0] = np.nan
        run.scale[[1, 2]] = [0, np.nan]
    rows = cli.summarize(_phases(own, other=other), 1)
    first = rows.loc[0]
    assert first.chronos2_available == 4 and first.chronos2_missing_outcome == 2
    assert first.chronos2_invalid_scale == 2 and first.chronos2_both == 1
    assert first.paired_scored == 1 and rows.loc[1, "paired_scored"] == 2
    assert np.isnan(first.chronos2_error) and first.comparison == "unscorable"
    assert first.chronos2_partial_error == 0.5 and first.coverage_steps == 8
    assert rows.loc[1, "chronos2_reference_issues"] == 1


# A fallback participates, but the incomplete estimate after a failure cannot support an age comparison.
def test_failed_and_fallback_issues() -> None:
    own = _issues(np.repeat([[2], [6], [4]], 96, axis=1))
    own.status[1] = "fallback"
    assert cli.summarize(_phases(own), 1).loc[0, "chronos2_error"] == 2
    own.status[2] = "failed"
    first = cli.summarize(_phases(own), 1).loc[0]
    assert first.chronos2_failed == 1 and first.paired_scored == 2
    assert first.chronos2_partial_error == 2 and np.isnan(first.chronos2_error)
    assert first.comparison == "unscorable"


# A discrepancy near the end must also fail pairing. One-sided skips are allowed.
def test_pairing_requires_identical_targets() -> None:
    own, other = _issues(np.ones((2, 96))), _issues(np.ones((2, 96)))
    other.y[1, -1] = 100
    with pytest.raises(ValueError, match="TARGET"):
        _phases(own, other=other)
    other.y[1, -1] = 0
    other.scale[1] = 4
    with pytest.raises(ValueError, match="SCALE"):
        _phases(own, other=other)
    other.status[1] = "short_history"
    assert cli.summarize(_phases(own, other=other), 1).loc[-1, "paired_scored"] == 24


# 3 issues at 1 and 1 issue at 5 give (1+5)/2 = 3. A second sensor at 7 gives (3+7)/2 = 5.
def test_equal_phase_and_sensor_weights() -> None:
    own = _issues(np.repeat([[2], [10], [2], [10], [2], [10]], 96, axis=1))
    own.status[[3, 5]] = "target_gap"
    parts = _phases(own, refresh=12)
    assert cli.summarize(parts, 1).loc[-1, "chronos2_error"] == 3
    parts += _phases(_issues(np.full((8, 96), 14)), refresh=12)
    rows = cli.summarize(parts, 2)
    assert rows.loc[-1, "chronos2_error"] == 5
    assert rows.loc[-1, "paired_scored"] == 12 * 48
    assert rows.loc[-1, "chronos2_availability"] == pytest.approx(5/6)


# A supported sensor cannot replace a missing phase of another sensor.
def test_missing_phase_blocks_aggregate() -> None:
    own = _issues(np.ones((6, 96)))
    own.status[1::3] = "low_coverage"
    parts = _phases(own, refresh=18)
    rows = cli.summarize(parts, 1)
    assert rows.loc[-1, "supported_phases"] == 2 and rows.loc[-1, "required_phases"] == 3
    assert rows.loc[-1, "chronos2_availability"] == pytest.approx(2/3)
    assert rows.chronos2_error.isna().all() and rows.chronos2_given_issue.isna().all()
    together = cli.summarize(parts + _phases(_issues(np.ones((6, 96))), refresh=18), 2)
    assert together.loc[0, "supported_sensors"] == 1 and together.loc[0, "required_sensors"] == 2
    assert together.chronos2_error.isna().all() and together.chronos2_ratio.isna().all()


# The second issue lacks the outcome of the last window only. Its reference still gets one vote.
def test_age_zero_counts_each_issue_once() -> None:
    own = _issues(np.repeat([[2], [8]], 96, axis=1))
    other = _issues(np.ones((2, 96)))
    own.y[1, 26] = other.y[1, 26] = np.nan
    rows = cli.summarize(_phases(own, other=other), 1)
    assert rows.loc[-1, "chronos2_error"] == pytest.approx((24 + 23 * 4)/47)
    assert rows.loc[-1, "chronos2_reference"] == 2.5 and rows.loc[23, "chronos2_reference"] == 1
    assert rows.loc[-1, "chronos2_ratio"] == pytest.approx((24 + 23 * 4)/47/2.5)
    assert rows.loc[-1, "contributing_issues"] == 2 and rows.loc[23, "contributing_issues"] == 1


# Check the archived 4- and 24-step scores separately on every synthetic issue, with a second metric path.
def test_age_zero_matches_stored_mase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs, snapshot, period, outages = _archives(tmp_path, monkeypatch)
    inputs, _ = cli.read_inputs(runs, snapshot, period, outages)
    for run in runs:
        metrics = pd.read_csv(run / "metrics.csv", parse_dates=["origin"])
        for sensor, (origins, end, pair, opened) in inputs.items():
            own = pair[run.name]
            for i, origin in enumerate(origins):
                q = np.column_stack([own.low[i], own.median[i], own.high[i]])
                for expected in window_metrics(own.y[i], q, (0.1, 0.5, 0.9), own.scale[i], (4, 24)):
                    h = expected["horizon_steps"]
                    stored = metrics[(metrics.sensor == sensor) & (metrics.context == "28d") &
                                     (metrics.origin == origin) & (metrics.horizon_steps == h)].MASE.item()
                    part = cli.phase(origins, end, pair, opened, h, 6, 0)
                    assert part.losses[run.name][i, 0] == pytest.approx(expected["MASE"])
                    assert round(part.losses[run.name][i, 0], 4) == round(stored, 4)


# A positive later loss and a perfect issue-time prefix cannot yield a finite ratio.
def test_zero_reference_has_no_ratio() -> None:
    own = _issues(np.ones(96))
    own.median[0, :4] = 0
    rows = cli.summarize(_phases(own), 1)
    assert rows.loc[-1, "chronos2_error"] > 0 and rows.chronos2_ratio.isna().all()
    assert rows.loc[0, "ag_snaive96_ratio"] == 1
    own.scale[0] = np.inf
    assert cli.summarize(_phases(own, other=_issues(np.ones(96), np.inf)), 1).chronos2_ratio.isna().all()


# A tie stops the initial range. Distinguish an isolated later win, a gap and a second run.
def test_strict_and_discontinuous_age_advantage() -> None:
    assert cli.ranges(np.array([0.8, 0.9, 1, 0.7, 1.2, np.nan, 0.6, 0.5]), np.ones(8)) == (7, 1, "6-7", "3")
    assert cli.ranges(np.array([1.0, 0.5, np.nan, 0.9]), np.ones(4)) == (3, None, "", "1,3")
    assert cli.ranges(np.array([1.0, 1.1]), np.ones(2)) == (None, None, "", "")


# Two open slots, one covered. Two additional closed slots are both covered but still affect point error.
def test_hall_coverage_uses_original_open_slots() -> None:
    own = _issues(np.zeros(96))
    own.median[0, :4] = [-2, 0, 0, 0]
    own.low[0, :4], own.high[0, :4] = [-3, -1, 0, 0], [-1, 1, 0, 0]
    slots = np.zeros((1, 96), dtype=bool)
    slots[0, :2] = True
    rows = cli.summarize(_phases(own, opened=slots), 1)
    assert rows.loc[0, "coverage_steps"] == 2 and rows.loc[0, "chronos2_cov80"] == 0.5
    assert rows.loc[0, "chronos2_error"] == 0.25
    assert rows.loc[0, "chronos2_negative_q10"] == 0.5 and rows.loc[0, "chronos2_negative_median"] == 0.25
    assert rows.loc[1, "chronos2_cov80"] == 1 and np.isnan(rows.loc[2, "chronos2_cov80"])
    assert rows.loc[-1, "coverage_steps"] == 3 and rows.loc[-1, "chronos2_cov80"] == pytest.approx(2/3)


# One phase reduces to the existing calendar bootstrap. A second sensor's opposite wave cancels on shared draws.
def test_paired_calendar_intervals() -> None:
    wave = np.arange(120) // 4 % 7 - 3
    own = _issues(np.repeat((5 + wave)[:, None], 96, axis=1))
    own.status[28:40] = "recent_gap"
    part, = _phases(own)
    values = pd.Series(1 + wave/2, index=pd.date_range(START, periods=120, freq="6h")).drop(part.origins[28:40])
    rows = cli.summarize([part], 1)
    for days in (1, 7):
        columns = ["difference", f"low_block{days}", f"high_block{days}"]
        expected = block_bootstrap(values, block_days=days)
        assert tuple(rows.loc[0, columns]) == pytest.approx(expected)
        assert tuple(rows.loc[-1, columns]) == pytest.approx(expected)
    reverse = _issues(np.repeat((5 - wave)[:, None], 96, axis=1))
    reverse.status[:] = own.status
    both = cli.summarize(_phases(own, refresh=12) + _phases(reverse, refresh=12), 2)
    assert both.loc[-1, "difference"] == pytest.approx(1)
    assert both.low_block7.isna().all() and both.note_block7.eq("constant difference").all()
    own.status[1:-1] = "target_gap"
    sparse = cli.summarize(_phases(own), 1)
    assert sparse.note_block7.eq("empty draw").all() and sparse.high_block7.isna().all()
    assert sparse.accuracy_complete.all()
    short = cli.summarize(_phases(_issues(np.arange(96))), 1)
    assert short.note_block1.eq("short calendar").all()


# At age 4 the phases score 2 (three issues) and 6 (one issue), their prefixes 1 and 6. Only the first phase is covered.
# Equal phases give the ratio (2+6)/(1+6) and coverage 1/2. Phase ratios would average 1.5, pooled coverage is 3/4.
def test_unequal_phases_keep_equal_weights() -> None:
    own = _issues(np.repeat([[4], [12]] * 3, 96, axis=1))
    own.median[::2, :4] = 2
    own.low[::2] = -1
    own.status[[3, 5]] = "target_gap"
    row = cli.summarize(_phases(own, refresh=12), 1).loc[4]
    assert row.paired_scored == 4 and row.chronos2_error == 4 and row.chronos2_reference == 3.5
    assert row.chronos2_ratio == pytest.approx(8/7)
    assert row.chronos2_cov80 == 0.5


# Two sensors overlap on 22 of 38 dates and lose different issues, so their phases have unequal request counts.
# Resample the dates of the joint calendar one by one, average in each sensor-phase, then weight the four equally.
def test_intervals_with_different_sensor_periods() -> None:
    parts, days, deltas = [], [], []
    for first, factor, lost in ((0, 7, slice(1, 60, 6)), (8, 3, slice(40, 80, 4))):
        wave = np.arange(120) * factor % 11 + first
        own = _issues(np.repeat(wave[:, None], 96, axis=1))
        own.status[lost] = "recent_gap"
        origins = pd.date_range(START + pd.Timedelta(days=first), periods=120, freq="6h")
        pair = {C: own, Y: _issues(np.full((120, 96), 3.0))}
        for p in range(2):
            parts.append(cli.phase(origins, origins[-1] + pd.Timedelta("1d"), pair, np.ones((120, 96), bool), 4, 12, p))
            kept = np.arange(p, 120, 2)[own.status[p::2] == "ok"]
            days.append(first + kept // 4)
            deltas.append((wave[kept] - 3) / 2)
    rows = cli.summarize(parts, 2)
    for block in (7, 1):
        starts = np.random.default_rng(0).integers(0, 38, size=(2000, -(-38 // block)))
        drawn = ((starts[:, :, None] + np.arange(block)) % 38).reshape(2000, -1)[:, :38]
        means = []
        for day, delta in zip(days, deltas):
            sums, counts = np.zeros(38), np.zeros(38)
            np.add.at(sums, day, delta)
            np.add.at(counts, day, 1)
            means.append(sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1))
        expected = np.quantile(np.mean(means, axis=0), [0.025, 0.975])
        for age in (-1, 0):
            assert rows.loc[age, [f"low_block{block}", f"high_block{block}"]].tolist() == pytest.approx(expected)


# The second phase of this hall reads closed slots only. Point errors stay complete, coverage has no equal-weight mean.
# A failed issue leaves a finite but partial coverage. An invalid scale does not concern coverage at all.
def test_coverage_completeness_is_separate() -> None:
    own = _issues(np.ones((4, 96)))
    opened = np.ones((4, 96), dtype=bool)
    opened[1::2] = False
    first = cli.summarize(_phases(own, refresh=12, opened=opened), 1).loc[0]
    assert first.accuracy_complete and np.isnan(first.chronos2_cov80) and not first.cov80_complete
    assert cli.summarize(_phases(own, refresh=12), 1).cov80_complete.all()
    own.status[3] = "failed"
    failed = cli.summarize(_phases(own), 1).loc[0]
    assert failed.chronos2_cov80 == 1 and not failed.cov80_complete
    own.status[3] = "ok"
    own.scale[3] = np.nan
    other = _issues(np.full((4, 96), 3.0))
    other.scale[3] = np.nan
    unscaled = cli.summarize(_phases(own, other=other), 1).loc[0]
    assert unscaled.cov80_complete and not unscaled.accuracy_complete


# Build via the command entry point with real parsing and real input validation.
def _run(arguments: tuple, out: Path) -> None:
    runs, snapshot, period, outages = arguments
    argv = ["refresh_report.py", "--runs", *map(str, runs), "--snapshot", str(snapshot),
            "--out", str(out), "--task-set", period]
    if outages is not None:
        argv += ["--outages", str(outages)]
    with patch.object(sys, "argv", argv):
        cli.main()


# The full report has seven policies per type and all 384 ages, even when they are unavailable.
def test_refresh_output_is_deterministic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs, snapshot, period, outages = _archives(tmp_path, monkeypatch)
    a, b = tmp_path / "first", tmp_path / "second"
    _run((runs, snapshot, period, outages), a)
    _run((runs[::-1], snapshot, period, outages), b)
    assert sorted(p.name for p in a.iterdir()) == ["conditions.txt", "refresh.csv"]
    for path in a.iterdir():
        assert path.read_bytes() == (b / path.name).read_bytes()
    record = json.loads((a / "conditions.txt").read_text())
    assert record["refresh_sha256"] == sha256_file(a / "refresh.csv")
    assert record["sources"][C]["hashes"]["forecasts.csv.gz"] == sha256_file(runs[0] / "forecasts.csv.gz")
    table = pd.read_csv(a / "refresh.csv")
    assert not table.duplicated(["level", "group", "sensor", "refresh_hours", "horizon_steps",
                                 "offset_hours", "age_steps"]).any()
    types = table[table.level == "type"]
    assert set(types.group) == {"weather", "halls"} and len(types) == 2 * (7 + 384)
    assert types.age_steps.isna().sum() == 14
    assert len(table[(table.level == "phase") & table.age_steps.isna()]) == 2 * (1+2+3+4+1+2+3)
    policy = types[(types.group == "weather") & (types.refresh_hours == 24) & types.age_steps.isna()].iloc[0]
    assert policy.chronos2_unavailable == 12 and policy.censored == 3 and policy.paired_scored == 465
    # Mean age over 0..92 is 46. The mean absolute error on the ramp is age + 2.5, scale 96.
    assert policy.ag_snaive96_error == 1 and policy.chronos2_error == pytest.approx(48.5/96)
    assert policy.chronos2_reference == pytest.approx(2.5/96)
    assert policy.chronos2_ratio == pytest.approx(48.5/2.5)
    assert policy.initial_lower_end == policy.largest_lower_age == 92


# Refuse even a partially written directory, and never publish an invalid pair to a new one.
def test_output_refuses_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runs, snapshot, period, outages = _archives(tmp_path, monkeypatch)
    out = tmp_path / "report"
    out.mkdir()
    (out / "refresh.csv").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        _run((runs, snapshot, period, outages), out)
    assert (out / "refresh.csv").read_bytes() == b"keep"
    with pytest.raises(ValueError, match="DUPLICATE"):
        _run(([runs[0], runs[0]], snapshot, period, outages), tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


# This is 14 calendar dates even though only 12 days and 6 hours elapsed between paired observations.
def test_interval_span_counts_dates() -> None:
    own = _issues(np.repeat(np.arange(53)[:, None], 96, axis=1))
    own.status[:3] = "recent_gap"
    part, = _phases(own)
    expected = block_bootstrap(part.difference[0].dropna())
    row = cli.summarize([part], 1).loc[0]
    assert (row.difference, row.low_block7, row.high_block7) == pytest.approx(expected)


# Suppressing different issues can give equal marginal counts and still leave a smaller intersection.
def test_asymmetric_issues_keep_paired_denominators() -> None:
    own, other = _issues(np.ones((4, 96))), _issues(np.ones((4, 96)))
    own.status[0] = "short_history"
    other.status[1] = "excluded"
    own.y[2, 0] = other.y[2, 0] = np.nan
    rows = cli.summarize(_phases(own, other=other), 1)
    first = rows.loc[0]
    assert first.chronos2_available == first.ag_snaive96_available == 3
    assert first.chronos2_skipped_short_history == first.ag_snaive96_skipped_excluded == 1
    assert first.paired_available == 2 and first.paired_scored == 1
    assert rows.loc[-1, "paired_available"] == 48 and rows.loc[-1, "paired_scored"] == 47


# A missing opening-profile cell at a valid issue is a broken join, not evidence that the hall was closed.
def test_missing_open_slot_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = _archives(tmp_path, monkeypatch)
    original = cli.open_slots

    # Simulate one missing open step while leaving the snapshot and all forecast hashes intact.
    def incomplete(*values) -> pd.DataFrame:
        return original(*values).iloc[1:]

    with patch.object(cli, "open_slots", autospec=True, side_effect=incomplete):
        with pytest.raises(ValueError, match="OPEN SLOTS"):
            cli.read_inputs(*args)
