# Tests for benchmark/report.py on tiny harness runs over a synthetic snapshot (no network):
# - the files, and the reference against itself
# - refusal of mixed snapshots and of mixed task sets (6a.11)
# - point-only models without probabilistic metrics
# - failed origins left unimputed
# - the negative-quantile share, and the clipped visitor table on a hand example
# - the Diebold–Mariano sign
# - the common-origin report for a run on an origin subset
# - for covariate runs (Phase 4): the skill per sensor group, the DM tests against the values-only run, and the
#   oracle section
# - Phase 6a: Holm's correction on the hand example of the examiner review, the day bootstrap's grouping by Berlin
#   day, the family tests end to end, and the halls' open-slot coverage on a hand example
# - statistics v2 (protocol P2): the 28-lag DM column against statsmodels, Holm on it within each family and the
#   bandwidth wording; the 7-day circular block bootstrap on a hand example and on weekly-correlated days; F3 tests
#   Chronos-2 against both statistical baselines (P3)
# - runs merged as one model (--as): the same tables as one run on both sensors; overlapping sensors refused
# - seeds of one config merged as one model: per-origin losses equal the hand average over seeds; the per-seed cells;
#   seed merges that don't add up are refused
# - runs merged from a validation picks file (--picks): a pooled run's extra sensors enter no table
# - selection on validation: one pick per sensor and model family (tuned configs and covariate sets share a family),
#   never an oracle run, and only validation runs
# The report always runs the DM tests, which need statsmodels. So these tests run in the bench venv only.

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from benchmark.bands import widened_forecaster  # noqa: E402
from benchmark.models.mask_models import recent_mask_forecaster  # noqa: E402
from benchmark.metrics import METRICS  # noqa: E402
from benchmark.report import (DM_LONG_LAGS, FamilyTest, _berlin_days, bandwidth_wording,  # noqa: E402
                              block_bootstrap, cells, day_bootstrap, default_families, dm_tests, holm, load_runs,
                              make_report, model_family, picked_runs, validation_selection)
from benchmark.runner import naive_forecaster, run, seasonal_naive_forecaster  # noqa: E402
from benchmark.snapshot import MANIFEST_NAME, write_raw_csv  # noqa: E402
from benchmark.tasks import REPORT_STEPS, SensorTask  # noqa: E402

TIMES = pd.date_range("2026-01-01", "2026-02-10", freq="15min", inclusive="left")  # 40 days of 15-min rows
PATTERN = np.round(10 + 5 * np.sin(np.arange(96) * 2 * np.pi / 96), 3)


# Writes a snapshot with a weather-like sensor "W" (a daily pattern plus a slow trend, so seasonal naive isn't exact)
# and a visitor counter "V" (always 2 by default), and returns its folder and their tasks (4-day test: 13 origins).
def _snapshot(tmp_path: Path, name: str = "snapshot", shift: float = 0.0,
              visitors: Optional[np.ndarray] = None) -> tuple[Path, dict[str, SensorTask]]:
    snapshot_dir = tmp_path / name
    w = np.tile(PATTERN, len(TIMES) // 96) + np.arange(len(TIMES)) * 0.001 + shift
    v = np.full(len(TIMES), 2.0) if visitors is None else visitors
    files = {"W": pd.DataFrame({"created_at": TIMES, "temperature": w}),
             "V": pd.DataFrame({"created_at": TIMES, "visitors_total": v})}
    sensors = {s: {"file": f"raw/{s}.csv.gz", "sha256": write_raw_csv(df, snapshot_dir / "raw" / f"{s}.csv.gz")}
               for s, df in files.items()}
    (snapshot_dir / MANIFEST_NAME).write_text(json.dumps({"snapshot_id": name, "sensors": sensors}))
    tasks = {"W": SensorTask("temperature", "AVG", "regular", "2026-02-01", "2026-02-05"),
             "V": SensorTask("visitors_total", "MAX", "visitors", "2026-02-01", "2026-02-05")}
    return snapshot_dir, tasks


# Every quantile at -1: a forecaster whose whole interval is below 0.
def _negative_forecaster(contexts, horizon, levels, seed):
    return np.full((len(contexts), horizon, len(levels)), -1.0), ["ok"] * len(contexts)


# Naive forecasts with a NaN at the first origin (marked failed by the runner).
def _failing_forecaster(contexts, horizon, levels, seed):
    quantiles, status = naive_forecaster(contexts, horizon, levels, seed)
    quantiles[0, 0, 0] = np.nan
    return quantiles, status


# Runs a forecaster on the given context lengths (days; default 1) into tmp_path/runs.
def _run(tmp_path: Path, forecaster, model: str, snapshot=None, params=None, context_days=(1,)) -> Path:
    snapshot_dir, tasks = snapshot or _snapshot(tmp_path)
    return run(forecaster, model, snapshot_dir, tmp_path / "runs", tasks=tasks, context_days=context_days,
               run_id=model, model_params=params)


def test_report_files_and_the_reference_against_itself(tmp_path):
    snapshot = _snapshot(tmp_path)
    runs = [_run(tmp_path, seasonal_naive_forecaster(96), "snaive", snapshot),
            _run(tmp_path, naive_forecaster, "naive", snapshot, context_days=(1, 2))]  # models differ in contexts
    report = make_report(runs, tmp_path / "reports", ("snaive", 1), tasks=snapshot[1], report_id="r")

    assert "| snaive | 2d |" not in (report / "summary.md").read_text()  # no rows for cells that never ran
    assert "| naive | 2d |" in (report / "summary.md").read_text()
    for name in ("cells.csv", "relative.csv", "skill.csv", "dm.csv", "clipped_visitors.csv", "failures.csv",
                 "summary.md", "report.json"):
        assert (report / name).exists()
    relative = pd.read_csv(report / "relative.csv")
    own = relative[(relative["model"] == "snaive") & (relative["sensor"] == "W")]
    assert np.allclose(own["relative_error"], 1.0)
    with pytest.raises(FileExistsError):
        make_report(runs, tmp_path / "reports", ("snaive", 1), tasks=snapshot[1], report_id="r")


def test_runs_from_different_snapshots_are_refused(tmp_path):
    first = _run(tmp_path, naive_forecaster, "naive", _snapshot(tmp_path))
    other = _run(tmp_path, seasonal_naive_forecaster(96), "snaive", _snapshot(tmp_path, "other", shift=1.0))
    with pytest.raises(ValueError, match="DIFFERS"):
        make_report([first, other], tmp_path / "reports", ("snaive", 1), tasks=_snapshot(tmp_path)[1])


# 6a.11: runs of different task sets don't mix; a run.json without "task_set" (before 6a.11) counts as october.
def test_runs_from_different_task_sets_are_refused(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    old = _run(tmp_path, seasonal_naive_forecaster(96), "snaive", (snapshot_dir, tasks))
    record = json.loads((old / "run.json").read_text())
    del record["task_set"]
    (old / "run.json").write_text(json.dumps(record))
    october = run(naive_forecaster, "naive", snapshot_dir, tmp_path / "runs", tasks=tasks, context_days=(1,),
                  run_id="naive", task_set="october")
    # Keep every other identity field equal to isolate the task-set check in the loader.
    january = tmp_path / "january"
    january.mkdir()
    (january / "run.json").write_text(json.dumps(dict(record, run_id="naive_jan", task_set="january")))
    (january / "metrics.csv").write_bytes((old / "metrics.csv").read_bytes())

    records, _ = load_runs([old, october])
    assert {r["task_set"] for r in records.values()} == {"october"}
    with pytest.raises(ValueError, match="TASK SET"):
        load_runs([old, january])


def test_point_only_models_get_no_probabilistic_metrics(tmp_path):
    snapshot = _snapshot(tmp_path)
    runs = [_run(tmp_path, seasonal_naive_forecaster(96), "snaive", snapshot),
            _run(tmp_path, naive_forecaster, "point", snapshot, params={"point_only": True})]
    report = make_report(runs, tmp_path / "reports", ("snaive", 1), tasks=snapshot[1], report_id="r")
    cells = pd.read_csv(report / "cells.csv")
    point = cells[cells["model"] == "point"]
    assert point[["QL", "SQL", "COV80"]].isna().all().all() and point["MAE"].notna().all()
    relative = pd.read_csv(report / "relative.csv")
    assert not ((relative["model"] == "point") & (relative["metric"] == "SQL")).any()


def test_a_failed_origin_is_reported_not_imputed(tmp_path):
    snapshot = _snapshot(tmp_path)
    runs = [_run(tmp_path, seasonal_naive_forecaster(96), "snaive", snapshot),
            _run(tmp_path, _failing_forecaster, "flaky", snapshot)]
    report = make_report(runs, tmp_path / "reports", ("snaive", 1), tasks=snapshot[1], report_id="r")
    relative = pd.read_csv(report / "relative.csv")
    flaky = relative[(relative["model"] == "flaky") & (relative["sensor"] == "W") & (relative["metric"] == "MASE")]
    assert flaky["relative_error"].isna().all() and flaky["note"].str.contains("UNPAIRED").all()
    assert pd.read_csv(report / "failures.csv").query("model == 'flaky' and sensor == 'W'")["failed"].iloc[0] == 1


def test_negative_share_and_clipped_visitor_metrics_by_hand(tmp_path):
    snapshot = _snapshot(tmp_path)
    runs = [_run(tmp_path, seasonal_naive_forecaster(96), "snaive", snapshot),
            _run(tmp_path, _negative_forecaster, "negative", snapshot)]
    report = make_report(runs, tmp_path / "reports", ("snaive", 1), tasks=snapshot[1], report_id="r")

    cells = pd.read_csv(report / "cells.csv").query("model == 'negative' and sensor == 'V'")
    assert (cells["negative_q0.1"] == 1.0).all() and (cells["MAE"] == 3.0).all()  # y = 2, forecast -1
    clipped = pd.read_csv(report / "clipped_visitors.csv").query("model == 'negative'")
    # Clipped to 0 with y = 2: MAE = 2; QL = mean over deciles of 2·τ·2 = 4·mean(τ) = 2; nothing covered.
    assert set(clipped["sensor"]) == {"V"}
    assert np.allclose(clipped["MAE"], 2.0) and np.allclose(clipped["QL"], 2.0) and (clipped["COV80"] == 0).all()


def test_clipping_changes_nothing_for_non_negative_forecasts(tmp_path):
    # Visitors with closed (0) nights and noise, so the scale is finite and differs per origin and seasonal naive isn't
    # exact. Its forecasts are copies of past values (>= 0), so the clipped table must equal the main one.
    noise = np.random.default_rng(0).normal(0, 3, len(TIMES))
    visitors = np.maximum((np.tile(PATTERN, len(TIMES) // 96) - 10) * 20 + noise, 0)
    snapshot = _snapshot(tmp_path, visitors=visitors)
    runs = [_run(tmp_path, seasonal_naive_forecaster(96), "snaive", snapshot)]
    report = make_report(runs, tmp_path / "reports", ("snaive", 1), tasks=snapshot[1], report_id="r")

    cells = pd.read_csv(report / "cells.csv").query("sensor == 'V'").set_index("horizon_steps")
    clipped = pd.read_csv(report / "clipped_visitors.csv").set_index("horizon_steps")
    assert cells["SQL"].notna().all() and (cells["SQL"] > 0).all()
    for metric in ("MAE", "MASE", "QL", "SQL", "COV80"):
        assert np.allclose(clipped[metric], cells[metric]), metric


def test_dm_statistic_is_negative_for_a_model_with_lower_losses():
    rng = np.random.default_rng(0)
    origins = pd.date_range("2026-02-01", periods=60, freq="6h")
    rows = []
    for model, level in (("ref", 1.0), ("good", 0.5)):
        for h in REPORT_STEPS:
            losses = level + rng.normal(0, 0.1, len(origins))
            rows += [{"model": model, "sensor": "S", "context": "1d", "horizon_steps": h, "origin": o,
                      "MAE": v, "QL": v} for o, v in zip(origins, losses)]
    records = {"ref": {"model_params": {}}, "good": {"model_params": {}}}
    table = dm_tests(pd.DataFrame(rows), records, ("ref", 1)).query("model == 'good'")
    assert len(table) == 2 * len(REPORT_STEPS)
    assert (table["statistic"] < 0).all() and (table["pvalue"] < 0.05).all()


# The second DM column (protocol P2): the same test with 28 lags (7 days of 6-hourly origins), equal to a direct
# statsmodels call, in dm.csv as in families.csv.
def test_dm_tests_add_a_28_lag_column_equal_to_statsmodels():
    from statsmodels.tsa.api import diebold_mariano_test
    rng = np.random.default_rng(1)
    origins = pd.date_range("2026-02-01", periods=60, freq="6h")
    losses = {"ref": 1.0 + rng.normal(0, 0.2, len(origins)), "good": 0.9 + rng.normal(0, 0.2, len(origins))}
    rows = [{"model": m, "sensor": "S", "context": "1d", "horizon_steps": h, "origin": o, "MAE": v, "QL": v}
            for m, values in losses.items() for h in REPORT_STEPS for o, v in zip(origins, values)]
    records = {"ref": {"model_params": {}}, "good": {"model_params": {}}}
    row = dm_tests(pd.DataFrame(rows), records, ("ref", 1)).query("model == 'good' and loss == 'MAE'").iloc[0]
    direct = diebold_mariano_test(np.zeros(len(origins)), losses["good"], losses["ref"], criterion=lambda y, f: f,
                                  horizon=4, harvey_adj=True, lags=28)
    assert DM_LONG_LAGS == 28 and row["lags_28"] == 28 and row["lags"] == 4  # primary: max(3, ceil(60^(1/3)))
    assert row["pvalue_28"] == pytest.approx(direct.pvalue, rel=1e-12)
    assert row["statistic_28"] == pytest.approx(direct.statistic, rel=1e-12)
    assert row["pvalue_28"] != pytest.approx(row["pvalue"], rel=1e-6)



def test_common_origins_score_every_model_on_the_subset_runs_origins(tmp_path):
    # Noisy visitors with closed nights (a finite, origin-specific scale, so MASE pairs exist).
    noise = np.random.default_rng(0).normal(0, 3, len(TIMES))
    snapshot_dir, tasks = _snapshot(tmp_path, visitors=np.maximum((np.tile(PATTERN, len(TIMES) // 96) - 10) * 20
                                                                  + noise, 0))
    full = run(seasonal_naive_forecaster(96), "snaive", snapshot_dir, tmp_path / "runs", tasks=tasks,
               context_days=(1,), run_id="snaive")
    subset = run(_negative_forecaster, "subset", snapshot_dir, tmp_path / "runs", tasks={"V": tasks["V"]},
                 context_days=(1,), run_id="subset", origin_stride=4)  # 4 of 13 origins, visitors only
    report = make_report([full, subset], tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="r",
                         common=True)

    cells = pd.read_csv(report / "cells.csv")
    assert set(cells["sensor"]) == {"V"} and (cells["n_origins"] == 4).all()
    relative = pd.read_csv(report / "relative.csv")
    assert (relative["n_origins"] == 4).all() and relative["relative_error"].notna().all()
    # The clipped table uses only the 4 common origins: clipped at 0, the subset's MAE over 24 h is the mean of y.
    clipped = pd.read_csv(report / "clipped_visitors.csv").query("model == 'subset' and horizon_steps == 96")
    y = pd.read_csv(subset / "forecasts.csv.gz")["y"]
    assert clipped["MAE"].iloc[0] == pytest.approx(y.mean())
    # The reference ran on all 13 origins; its forecasts are copies of past values (>= 0), so its clipped scores must
    # equal its cells, which use only the 4 common origins.
    ref_clipped = pd.read_csv(report / "clipped_visitors.csv").query("model == 'snaive'").set_index("horizon_steps")
    ref_cells = cells.query("model == 'snaive'").set_index("horizon_steps")
    assert np.allclose(ref_clipped["MAE"], ref_cells["MAE"])
    assert json.loads((report / "report.json").read_text())["common_origins"] == 4
    failures = pd.read_csv(report / "failures.csv").query("model == 'subset'")
    assert (failures["valid_origins"] == 13).all() and (failures["evaluated_origins"] == 4).all()
    assert (failures[["ok", "fallback", "failed"]].sum(axis=1) == failures["evaluated_origins"]).all()
    assert "Common origins only" in (report / "summary.md").read_text()
    assert "**Origin stride:** subset evaluated" in (report / "summary.md").read_text()
    full_report = make_report([full, subset], tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="all")
    assert (pd.read_csv(full_report / "cells.csv").query("model == 'snaive'")["n_origins"] == 13).all()


# Naive forecasts plus `shift`, for a covariate run (the windows are accepted and ignored).
def _covariate_forecaster(shift: float):
    def forecast(contexts, horizon, levels, seed, covariates):
        quantiles, status = naive_forecaster(contexts, horizon, levels, seed)
        return quantiles + shift, status
    return forecast


def test_group_skill_and_dm_against_the_values_only_run(tmp_path):
    noise = np.random.default_rng(0).normal(0, 3, len(TIMES))
    snapshot_dir, tasks = _snapshot(tmp_path, visitors=np.maximum((np.tile(PATTERN, len(TIMES) // 96) - 10) * 20
                                                                  + noise, 0))
    out = tmp_path / "runs"
    runs = [run(seasonal_naive_forecaster(96), "snaive", snapshot_dir, out, tasks=tasks, context_days=(1,),
                run_id="snaive"),
            run(naive_forecaster, "naive", snapshot_dir, out, tasks=tasks, context_days=(1,), run_id="naive"),
            run(_covariate_forecaster(0.5), "naive+cal", snapshot_dir, out, tasks={"V": tasks["V"]},
                context_days=(1,), run_id="naive+cal", covariates="cal")]
    report = make_report(runs, tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="r")

    skill = pd.read_csv(report / "skill.csv").query("metric == 'MASE' and horizon_steps == 96").set_index(
        ["model", "group"])
    assert skill.loc[("naive", "main"), "n_sensors"] == 2
    assert skill.loc[[("naive", g) for g in ("main", "halls", "weather")], "skill"].notna().all()
    assert np.isnan(skill.loc[("naive+cal", "main"), "skill"])  # covers the halls only
    assert skill.loc[("naive+cal", "halls"), "skill"] == pytest.approx(
        1 - pd.read_csv(report / "relative.csv").query(
            "metric == 'MASE' and horizon_steps == 96 and model == 'naive+cal'")["relative_error"].iloc[0])
    dm = pd.read_csv(report / "dm_base.csv")
    assert set(dm["model"]) == {"naive+cal"} and set(dm["base"]) == {"naive"} and set(dm["sensor"]) == {"V"}
    assert (dm["n_origins"] == 13).all() and dm["statistic"].notna().all()
    summary = (report / "summary.md").read_text()
    assert "| naive+cal | 1d | halls |" in summary and "Oracle runs" not in summary


# A "0 when closed" run names its unmasked base in model_params.base_model; dm_base pairs it with that run.
def test_dm_base_pairs_a_masked_run_with_its_named_base(tmp_path):
    noise = np.random.default_rng(0).normal(0, 3, len(TIMES))
    snapshot_dir, tasks = _snapshot(tmp_path, visitors=np.maximum((np.tile(PATTERN, len(TIMES) // 96) - 10) * 20
                                                                  + noise, 0))
    out, halls = tmp_path / "runs", {"V": tasks["V"]}
    runs = [run(seasonal_naive_forecaster(96), "snaive", snapshot_dir, out, tasks=tasks, context_days=(1,),
                run_id="snaive"),
            run(naive_forecaster, "naive", snapshot_dir, out, tasks=halls, context_days=(1,), run_id="naive"),
            run(_covariate_forecaster(0.5), "mask0_naive_t0.1+cal_open", snapshot_dir, out, tasks=halls,
                context_days=(1,), run_id="mask", covariates="cal_open", model_params={"base_model": "naive"})]
    dm = pd.read_csv(make_report(runs, tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="r") / "dm_base.csv")
    assert set(dm["model"]) == {"mask0_naive_t0.1+cal_open"} and set(dm["base"]) == {"naive"}


# A masked run without a covariate set (Phase 5: the profile comes from each context) is paired with its base too.
def test_dm_base_pairs_a_masked_run_without_a_covariate_set(tmp_path):
    noise = np.random.default_rng(0).normal(0, 3, len(TIMES))
    snapshot_dir, tasks = _snapshot(tmp_path, visitors=np.maximum((np.tile(PATTERN, len(TIMES) // 96) - 10) * 20
                                                                  + noise, 0))
    out, halls = tmp_path / "runs", {"V": tasks["V"]}
    forecast, params = recent_mask_forecaster(lambda: (naive_forecaster, {"point_only": True}), 0.5, "naive")
    runs = [run(seasonal_naive_forecaster(96), "snaive", snapshot_dir, out, tasks=tasks, context_days=(1,),
                run_id="snaive"),
            run(naive_forecaster, "naive", snapshot_dir, out, tasks=halls, context_days=(1,), run_id="naive"),
            run(forecast, "mask0_naive_recent_t0.5", snapshot_dir, out, tasks=halls, context_days=(1,),
                run_id="mask", model_params=params)]
    dm = pd.read_csv(make_report(runs, tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="r") / "dm_base.csv")
    assert set(dm["model"]) == {"mask0_naive_recent_t0.5"} and set(dm["base"]) == {"naive"}
    assert set(dm["loss"]) == {"MAE"} and (dm["n_origins"] == 13).all()


# A widened run ("<run>_w<c>", run_harness --band-factor) is paired with its raw run, on QL only: widening keeps the
# median, so the MAE can't differ.
def test_dm_base_pairs_a_widened_run_with_its_raw_run_on_ql_only(tmp_path):
    noise = np.random.default_rng(0).normal(0, 3, len(TIMES))
    snapshot_dir, tasks = _snapshot(tmp_path, visitors=np.maximum((np.tile(PATTERN, len(TIMES) // 96) - 10) * 20
                                                                  + noise, 0))
    out, halls = tmp_path / "runs", {"V": tasks["V"]}

    def spread(contexts, horizon, levels, seed):
        quantiles, status = naive_forecaster(contexts, horizon, levels, seed)
        return quantiles + (np.asarray(levels) - 0.5) * 10, status

    runs = [run(seasonal_naive_forecaster(96), "snaive", snapshot_dir, out, tasks=tasks, context_days=(1,),
                run_id="snaive"),
            run(spread, "spread", snapshot_dir, out, tasks=halls, context_days=(1,), run_id="spread"),
            run(widened_forecaster(spread, 2.0), "spread_w2", snapshot_dir, out, tasks=halls, context_days=(1,),
                run_id="spread_w2", model_params={"band_factor": 2.0, "base_model": "spread"})]
    dm = pd.read_csv(make_report(runs, tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="r") / "dm_base.csv")
    assert set(dm["model"]) == {"spread_w2"} and set(dm["base"]) == {"spread"}
    assert set(dm["loss"]) == {"QL"} and dm["statistic"].notna().all()


def test_oracle_runs_get_their_own_section(tmp_path):
    snapshot_dir = tmp_path / "snapshot"
    w = np.tile(PATTERN, len(TIMES) // 96) + np.arange(len(TIMES)) * 0.001
    raw = pd.DataFrame({"created_at": TIMES, "temperature": w, "humidity": 80.0, "global_radiation": 100.0,
                        "pressure_rel": 1000.0, "wind_speed_avg": 2.0})
    sha256 = write_raw_csv(raw, snapshot_dir / "raw" / "W.csv.gz")
    (snapshot_dir / MANIFEST_NAME).write_text(json.dumps(
        {"snapshot_id": "s", "sensors": {"W": {"file": "raw/W.csv.gz", "sha256": sha256}}}))
    tasks = {"W": SensorTask("temperature", "AVG", "regular", "2026-02-01", "2026-02-05")}
    out = tmp_path / "runs"
    runs = [run(seasonal_naive_forecaster(96), "snaive", snapshot_dir, out, tasks=tasks, context_days=(1,),
                run_id="snaive"),
            run(_covariate_forecaster(0.0), "naive+met_oracle", snapshot_dir, out, tasks=tasks, context_days=(1,),
                run_id="oracle", covariates="met_oracle")]
    summary = (make_report(runs, tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="r")
               / "summary.md").read_text()
    main, oracle = summary.split("# Oracle runs")
    assert "naive+met_oracle" not in main
    assert "| naive+met_oracle | 1d |" in oracle


# The examiner review's example (Phase 4 RQ3, p 0.033 / 0.024 / 0.31): after Holm none is significant at 0.05.
# By hand: sorted 0.024 × 3 = 0.072, 0.033 × 2 = 0.066 → raised to 0.072 (step-down keeps the order), 0.31 × 1.
def test_holm_on_the_examiner_review_example():
    adjusted, significant = holm(pd.Series([0.033, 0.024, 0.31]))
    assert adjusted.tolist() == pytest.approx([0.072, 0.072, 0.31]) and not significant.any()


# A declared test that couldn't be computed counts as p = 1: with it, 0.02 is multiplied by 2, not 1.
def test_holm_keeps_an_uncomputable_test_in_the_family():
    adjusted, significant = holm(pd.Series([0.02, np.nan]))
    assert adjusted.iloc[0] == pytest.approx(0.04) and np.isnan(adjusted.iloc[1]) and significant.tolist() == [
        True, False]


# Origins are naive UTC; days are Berlin days: 23:00 UTC on 31 Jan is 00:00 on 1 Feb in Berlin (UTC+1 in winter).
def test_bootstrap_resamples_whole_berlin_days():
    origins = pd.DatetimeIndex(["2026-01-31 18:00", "2026-01-31 23:00", "2026-02-01 06:00"])
    assert [str(d) for d in _berlin_days(origins)] == ["2026-01-31", "2026-02-01", "2026-02-01"]
    # Every day holds the same four values (0, 0, 0, 8), so every day has mean 2: resampling whole days always gives 2
    # (a zero-width interval), while resampling single origins would spread it.
    values = pd.Series([0.0, 0.0, 0.0, 8.0] * 5, index=pd.date_range("2026-02-01", periods=20, freq="6h"))
    assert day_bootstrap(values) == (2.0, 2.0, 2.0)


# By hand: three Berlin calendar days, the middle one without origins (kept as an empty day). A 7-day block spans the
# whole 3-day period, so every circular resample draws each day exactly once: the interval is the mean, (1+3+8)/3.
# The single-day bootstrap spreads the same values.
def test_block_bootstrap_draws_each_day_once_when_a_block_spans_the_period():
    values = pd.Series([1.0, 3.0, 8.0], index=pd.DatetimeIndex(["2026-02-01 06:00", "2026-02-01 12:00",
                                                                "2026-02-03 06:00"]))
    assert block_bootstrap(values, block_days=7) == (4.0, 4.0, 4.0)
    assert day_bootstrap(values)[2] > 4.0


# Loss differences that stay correlated within each week (+1 one week, -1 the next, for 8 weeks): resampling single
# days treats them as independent and gives a narrow interval; 7-day blocks keep the weeks and give a wider one.
# Expected width ratio: a block starting s days into a week averages 1 - 2s/7, whose mean square over s = 0..6 is
# 0.347, so the ratio is about sqrt(7 * 0.347) = 1.56; with 1-day blocks it would be about 1.
def test_block_bootstrap_widens_the_interval_for_weekly_correlated_days():
    origins = pd.date_range("2026-01-05", periods=56 * 4, freq="6h")  # Mondays at 00:00 UTC start each week
    week = np.asarray((origins - origins[0]).days // 7)
    noise = np.random.default_rng(0).normal(0, 0.1, len(origins))
    values = pd.Series(np.where(week % 2 == 0, 1.0, -1.0) + noise, index=origins)
    _, day_low, day_high = day_bootstrap(values)
    mean, low, high = block_bootstrap(values)
    assert mean == pytest.approx(values.mean()) and low <= mean <= high
    assert (high - low) > 1.3 * (day_high - day_low)


# The wording rule of protocol P2: robust only when significant after Holm under both lag settings.
def test_bandwidth_wording():
    assert bandwidth_wording(True, True) == "robust"
    assert bandwidth_wording(True, False) == "depends on the bandwidth"
    assert bandwidth_wording(False, True) == "depends on the bandwidth"
    assert bandwidth_wording(False, False) == "not significant"


# F3 tests Chronos-2 against both statistical baselines when they are in the report (P3 adds ag_savg672).
def test_f3_tests_chronos2_against_both_statistical_baselines():
    zero_shot = {"chronos2": (28,)}
    tests = default_families({"chronos2", "sf_mstl_arima", "ag_savg672", "ag_snaive96"}, ("ag_snaive96", 28),
                             zero_shot, {})
    f3 = [(t.model, t.against, t.context, t.against_context) for t in tests if t.family == "F3"]
    assert f3 == [("chronos2", "sf_mstl_arima", "28d", "28d"), ("chronos2", "ag_savg672", "28d", "28d")]
    without = default_families({"chronos2", "sf_mstl_arima", "ag_snaive96"}, ("ag_snaive96", 28), zero_shot, {})
    assert [t.against for t in without if t.family == "F3"] == ["sf_mstl_arima"]


# A family test end to end: naive against seasonal naive on both sensors, Holm within the family, the bootstrap
# interval around the MASE difference, and families.csv plus its summary section.
def test_family_tests_with_holm_and_bootstrap_interval(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    out = tmp_path / "runs"
    runs = [run(seasonal_naive_forecaster(96), "snaive", snapshot_dir, out, tasks=tasks, context_days=(1,),
                run_id="snaive"),
            run(naive_forecaster, "naive", snapshot_dir, out, tasks=tasks, context_days=(1,), run_id="naive")]
    report = make_report(runs, tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="r",
                         families=[FamilyTest("F1", "naive", "1d", "snaive", "1d"),
                                   FamilyTest("F9", "missing", "1d", "snaive", "1d")])
    families = pd.read_csv(report / "families.csv").set_index("sensor")
    assert set(families["family"]) == {"F1"} and set(families.index) == {"W", "V"}
    assert families.loc["W", "statistic"] > 0  # naive is worse than seasonal naive on the daily pattern
    w = families.loc["W"]
    assert w["pvalue_holm"] >= w["pvalue"] and w["MASE_difference_low"] <= w["MASE_difference"] <= w[
        "MASE_difference_high"]
    cells = pd.read_csv(report / "cells.csv").set_index(["model", "sensor", "horizon_steps"])
    assert w["MASE_difference"] == pytest.approx(cells.loc[("naive", "W", 96), "MASE"]
                                                 - cells.loc[("snaive", "W", 96), "MASE"])
    summary = (report / "summary.md").read_text()
    assert "# Test families" in summary and "# Per-type results" in summary and "## weather:" in summary


# Holm runs within each family: the same test in a second family of its own isn't corrected for the first family.
def test_holm_is_applied_within_each_family(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    out, weather = tmp_path / "runs", {"W": tasks["W"]}
    runs = [run(seasonal_naive_forecaster(96), "snaive", snapshot_dir, out, tasks=weather, context_days=(1,),
                run_id="snaive"),
            run(naive_forecaster, "naive", snapshot_dir, out, tasks=weather, context_days=(1,), run_id="naive"),
            run(_negative_forecaster, "negative", snapshot_dir, out, tasks=weather, context_days=(1,),
                run_id="negative")]
    report = make_report(runs, tmp_path / "reports", ("snaive", 1), tasks=weather, report_id="r",
                         families=[FamilyTest("F1", "naive", "1d", "snaive", "1d"),
                                   FamilyTest("F1", "negative", "1d", "snaive", "1d"),
                                   FamilyTest("F2", "naive", "1d", "snaive", "1d")])
    families = pd.read_csv(report / "families.csv")
    f1 = families[families["family"] == "F1"]
    f2 = families[families["family"] == "F2"].iloc[0]
    assert f2["pvalue_holm"] == pytest.approx(f2["pvalue"], rel=1e-9, abs=0)  # alone in its family (p ~ 1e-14)
    assert (f1["pvalue_holm"] >= f1["pvalue"]).all() and f1["pvalue_holm"].max() > f1["pvalue"].min()


# Statistics v2 end to end: the 28-lag p-values get their own Holm correction within each family, the bandwidth
# wording follows both decisions, the 7-day block interval sits next to the single-day one, and summary.md and
# report.json say so.
def test_family_tests_add_the_28_lag_holm_wording_and_block_interval(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    out, weather = tmp_path / "runs", {"W": tasks["W"]}
    runs = [run(seasonal_naive_forecaster(96), "snaive", snapshot_dir, out, tasks=weather, context_days=(1,),
                run_id="snaive"),
            run(naive_forecaster, "naive", snapshot_dir, out, tasks=weather, context_days=(1,), run_id="naive"),
            run(_negative_forecaster, "negative", snapshot_dir, out, tasks=weather, context_days=(1,),
                run_id="negative")]
    report = make_report(runs, tmp_path / "reports", ("snaive", 1), tasks=weather, report_id="r",
                         families=[FamilyTest("F1", "naive", "1d", "snaive", "1d"),
                                   FamilyTest("F1", "negative", "1d", "snaive", "1d")])
    families = pd.read_csv(report / "families.csv")
    adjusted, significant = holm(families["pvalue_28"])
    assert families["pvalue_holm_28"].tolist() == pytest.approx(adjusted.tolist(), rel=1e-12, abs=0)  # p ~ 1e-20
    assert families["significant_holm_28"].tolist() == significant.tolist()
    assert (families["lags_28"] == 28).all()
    assert families["bandwidth"].tolist() == [bandwidth_wording(a, b) for a, b in zip(
        families["significant_holm"], families["significant_holm_28"])]
    for _, row in families.iterrows():
        mean, low, high = row[["MASE_difference", "MASE_difference_low_block7", "MASE_difference_high_block7"]]
        assert low <= mean <= high
        assert row["interval_excludes_0_block7"] == bool(low > 0 or high < 0)
    summary = (report / "summary.md").read_text()
    assert "pvalue_holm_28" in summary and "bandwidth" in summary and "MASE_difference_low_block7" in summary
    record = json.loads((report / "report.json").read_text())
    assert record["dm"]["long_lags"] == 28
    assert record["block_bootstrap"] == {"samples": 2000, "seed": 0, "block_days": 7,
                                         "unit": "Berlin calendar day, circular"}


# Halls' open-slot coverage by hand: visitors are 5 in UTC slots 0-47 and 0 in slots 48-95 every day, so the
# 28-day profile marks exactly slots 0-47 open. An all-zero forecast covers every closed step (y = 0) and no open one:
# COV80 = 0.5 over 24 h, COV80_open = 0, with 48 open steps per origin. The weather sensor gets no open-slot value.
def test_open_slot_coverage_by_hand(tmp_path):
    visitors = np.tile(np.r_[np.full(48, 5.0), np.zeros(48)], len(TIMES) // 96)
    snapshot_dir, tasks = _snapshot(tmp_path, visitors=visitors)

    def zeros(contexts, horizon, levels, seed):
        return np.zeros((len(contexts), horizon, len(levels))), ["ok"] * len(contexts)

    out = tmp_path / "runs"
    runs = [run(seasonal_naive_forecaster(96), "snaive", snapshot_dir, out, tasks=tasks, context_days=(1,),
                run_id="snaive"),
            run(zeros, "zeros", snapshot_dir, out, tasks=tasks, context_days=(1,), run_id="zeros")]
    report = make_report(runs, tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="r",
                         snapshot_dir=snapshot_dir)
    cells = pd.read_csv(report / "cells.csv").set_index(["model", "sensor", "horizon_steps"])
    v = cells.loc[("zeros", "V", 96)]
    assert v["COV80"] == pytest.approx(0.5) and v["COV80_open"] == 0.0 and v["n_open_steps"] == 48 * 13
    assert np.isnan(cells.loc[("zeros", "W", 96), "COV80_open"])
    with pytest.raises(ValueError, match="NOT THE RUNS' SNAPSHOT"):
        make_report(runs, tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="r2",
                    snapshot_dir=_snapshot(tmp_path, name="other")[0])


def test_model_family_strips_the_set_and_the_tuned_config():
    assert model_family("ag_deepar_tuned_c672-lr0.001+cal") == "ag_deepar"
    assert model_family("chronos2+cal_open_wx") == "chronos2" and model_family("ag_ets") == "ag_ets"


# Two tuned configs (one with a covariate set) form one family per sensor; the lower SQL wins. An oracle run and a run
# on uncommitted code are never picked, even with the lowest SQL. A test-period run and a missing context are refused.
def test_validation_selection_picks_one_candidate_per_family_and_sensor(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    out = tmp_path / "runs"

    def offset(c):  # naive forecasts shifted by c
        def forecast(contexts, horizon, levels, seed):
            quantiles, status = naive_forecaster(contexts, horizon, levels, seed)
            return quantiles + c, status
        return forecast

    def candidate(forecaster, model, run_id, oracle=False, dirty=False):
        run_dir = run(forecaster, model, snapshot_dir, out, tasks=tasks, period="validation", context_days=(1,),
                      run_id=run_id)
        record = json.loads((run_dir / "run.json").read_text())
        record["code"]["dirty"] = dirty  # the test suite may itself run on uncommitted code
        if oracle:
            record["covariates"] = {"oracle": True}  # mark it as an oracle run (its forecasts don't matter here)
        (run_dir / "run.json").write_text(json.dumps(record))
        return run_dir

    runs = [candidate(offset(1.0), "m_tuned_a", "a"), candidate(offset(5.0), "m_tuned_b+cal", "b"),
            candidate(seasonal_naive_forecaster(96), "m+met_oracle", "o", oracle=True),
            candidate(offset(0.0), "m_tuned_d", "d", dirty=True)]
    table = validation_selection(runs, context="1d").set_index(["sensor", "model"])
    assert set(table["family"]) == {"m"}
    assert table.loc[("W", "m_tuned_a"), "selected"] and not table.loc[("W", "m_tuned_b+cal"), "selected"]
    for other in ("m+met_oracle", "m_tuned_d"):
        assert not table.loc[("W", other), "selected"]
        assert table.loc[("W", other), "mean_SQL"] < table.loc[("W", "m_tuned_a"), "mean_SQL"]
    assert not table.loc["V", "selected"].any()  # constant visitors: scale 0, SQL undefined, so no pick
    with pytest.raises(ValueError, match="NO RUN HAS ROWS AT CONTEXT 28d"):
        validation_selection(runs, context="28d")
    test_run = run(offset(0.0), "m_tuned_c", snapshot_dir, out, tasks=tasks, context_days=(1,), run_id="c")
    with pytest.raises(ValueError, match="IS NOT A VALIDATION RUN"):
        validation_selection([test_run], context="1d")


# Two runs of one forecaster on disjoint sensors, merged as "m", give exactly the cells and skill of one run on both
# sensors; merging runs that share a sensor is refused.
def test_runs_merged_as_one_model_equal_one_run_on_all_sensors(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    out = tmp_path / "runs"
    ref = run(seasonal_naive_forecaster(96), "snaive", snapshot_dir, out, tasks=tasks, context_days=(1,), run_id="ref")
    whole = run(naive_forecaster, "m", snapshot_dir, out, tasks=tasks, context_days=(1,), run_id="whole")
    w = run(naive_forecaster, "m_w", snapshot_dir, out, tasks={"W": tasks["W"]}, context_days=(1,), run_id="w")
    v = run(naive_forecaster, "m_v", snapshot_dir, out, tasks={"V": tasks["V"]}, context_days=(1,), run_id="v")
    one = make_report([ref, whole], tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="one")
    merged = make_report([ref, w, v], tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="merged",
                         aliases={str(w): "m", str(v): "m"})
    for name in ("cells.csv", "skill.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(one / name), pd.read_csv(merged / name))
    assert json.loads((merged / "report.json").read_text())["merged"] == {"m": {"w": "m_w", "v": "m_v"}}
    with pytest.raises(ValueError, match="SHARE SENSORS"):
        make_report([ref, w, whole], tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="bad",
                    aliases={str(w): "m", str(whole): "m"})
    with pytest.raises(ValueError, match="TWO RUNS OF MODEL m"):  # whole isn't aliased: no silent merge
        make_report([ref, whole, v], tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="bad2",
                    aliases={str(v): "m"})
    strided = run(naive_forecaster, "m_s", snapshot_dir, out, tasks={"V": tasks["V"]}, context_days=(1,),
                  run_id="s", origin_stride=2)
    with pytest.raises(ValueError, match="ORACLE OR origin_stride"):
        make_report([ref, w, strided], tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="bad3",
                    aliases={str(w): "m", str(strided): "m"})


# Naive forecasts shifted by c plus 0.1 × seed: each seed of one config scores differently.
def _seeded(c: float):
    def forecast(contexts, horizon, levels, seed):
        quantiles, status = naive_forecaster(contexts, horizon, levels, seed)
        return quantiles + c + 0.1 * seed, status
    return forecast


# Three seeds of one config merged as "m": every per-origin metric is the mean over the seeds' metrics.csv rows, the
# cells and family test are built on those means, seeds.csv holds each seed's own cell means, and failures.csv lists
# every seed's run.
def test_seeds_of_one_config_are_averaged_per_origin(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    out = tmp_path / "runs"
    ref = run(seasonal_naive_forecaster(96), "snaive", snapshot_dir, out, tasks=tasks, context_days=(1,), run_id="ref")
    seeds = [run(_seeded(0.5), "m_tuned_a", snapshot_dir, out, tasks=tasks, context_days=(1,), seed=s, run_id=f"a{s}")
             for s in (0, 1, 2)]
    aliases = {str(d): "m" for d in seeds}
    report = make_report([ref, *seeds], tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="r",
                         aliases=aliases, families=[FamilyTest("F7", "m", "1d", "snaive", "1d")])

    keys = ["sensor", "context", "origin", "horizon_steps"]
    per_seed = pd.concat([pd.read_csv(d / "metrics.csv", parse_dates=["origin"]).assign(seed=s)
                          for s, d in enumerate(seeds)])
    hand = per_seed.groupby(keys)[list(METRICS)].mean()
    _, metrics = load_runs([ref, *seeds], aliases)
    own = metrics[metrics["model"] == "m"].set_index(keys)[list(METRICS)]
    assert len(own) == len(pd.read_csv(seeds[0] / "metrics.csv"))  # one row per origin, not per seed
    pd.testing.assert_frame_equal(own.sort_index(), hand.sort_index())
    assert (own["MAE"] != per_seed[per_seed["seed"] == 0].set_index(keys)["MAE"]).all()  # the seeds do differ

    cells = pd.read_csv(report / "cells.csv").set_index(["model", "sensor", "context", "horizon_steps"])
    hand_cells = hand.groupby(["sensor", "context", "horizon_steps"]).mean()
    for sensor in ("W", "V"):
        for h in REPORT_STEPS:
            cell = cells.loc[("m", sensor, "1d", h)]
            assert cell["MAE"] == pytest.approx(hand_cells.loc[(sensor, "1d", h), "MAE"])
            assert cell["n_origins"] == 13 and cell["n_seeds"] == 3
    assert (cells.loc["snaive", "n_seeds"] == 1).all()

    family = pd.read_csv(report / "families.csv").set_index("sensor").loc["W"]
    ref_mae = pd.read_csv(ref / "metrics.csv").query("sensor == 'W' and horizon_steps == 96")["MAE"].mean()
    assert family["n_origins"] == 13
    assert family["mean_loss_difference"] == pytest.approx(hand.loc["W"].xs(96, level="horizon_steps")["MAE"].mean()
                                                           - ref_mae)

    table = pd.read_csv(report / "seeds.csv")
    assert set(table["model"]) == {"m"} and sorted(table["seed"].unique()) == [0, 1, 2]
    one = table.set_index(["seed", "sensor", "context", "horizon_steps"]).loc[(1, "W", "1d", 96)]
    assert one["MASE"] == pytest.approx(per_seed.query("seed == 1 and sensor == 'W' and horizon_steps == 96")[
        "MASE"].mean())
    assert one["n_origins"] == 13
    seed_mean = table[(table["sensor"] == "W") & (table["horizon_steps"] == 96)]["MASE"].mean()
    assert seed_mean == pytest.approx(cells.loc[("m", "W", "1d", 96), "MASE"])

    failures = pd.read_csv(report / "failures.csv")
    assert sorted(failures.loc[(failures["model"] == "m") & (failures["sensor"] == "W"), "seed"]) == [0, 1, 2]
    assert set(failures.loc[failures["model"] == "m", "run_id"]) == {"a0", "a1", "a2"}
    assert json.loads((report / "report.json").read_text())["seeds"] == {"m": [0, 1, 2]}


# Seed merges that don't add up are refused: one seed twice, seeds keeping different sensors or origins, configs with
# different seed sets, and a kept sensor the run doesn't have.
def test_seed_merges_that_dont_add_up_are_refused(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    out = tmp_path / "runs"

    def seed_run(model, seed, run_id, sensors=("W", "V"), context_days=(1,)):
        return run(_seeded(0.5), model, snapshot_dir, out, tasks={s: tasks[s] for s in sensors},
                   context_days=context_days, seed=seed, run_id=run_id)

    a0, a1 = seed_run("m_tuned_a", 0, "a0"), seed_run("m_tuned_a", 1, "a1")
    as_m = lambda *dirs: {str(d): "m" for d in dirs}  # noqa: E731
    with pytest.raises(ValueError, match="SEED 0 OF m_tuned_a TWICE"):
        load_runs([a0, seed_run("m_tuned_a", 0, "a0_again")], as_m(a0, out / "a0_again"))
    with pytest.raises(ValueError, match="KEEP DIFFERENT SENSORS"):
        load_runs([a0, seed_run("m_tuned_a", 2, "a2_w", sensors=("W",))], as_m(a0, out / "a2_w"))
    with pytest.raises(ValueError, match="DIFFER IN ORIGINS"):
        load_runs([a0, seed_run("m_tuned_a", 3, "a3_long", context_days=(1, 2))], as_m(a0, out / "a3_long"))
    b0 = seed_run("m_tuned_b", 0, "b0", sensors=("V",))
    w0, w1 = seed_run("m_tuned_w", 0, "w0", sensors=("W",)), seed_run("m_tuned_w", 1, "w1", sensors=("W",))
    with pytest.raises(ValueError, match="DIFFERENT SEEDS"):
        load_runs([w0, w1, b0], as_m(w0, w1, b0))
    with pytest.raises(ValueError, match="HAS NO SENSORS \\['X'\\]"):
        load_runs([a0, a1], as_m(a0, a1), sensors={str(a0): ["W", "X"], str(a1): ["W"]})


# Writes a picks file like scripts/select_on_validation.py: (sensor, model, family, selected) rows.
def _picks(path: Path, rows: list[tuple[str, str, bool]]) -> Path:
    pd.DataFrame([{"sensor": s, "model": m, "family": model_family(m), "selected": sel} for s, m, sel in rows]).to_csv(
        path, index=False)
    return path


# A pooled config p ran on W and V but was picked only on W; config q was picked on V. Merged from the picks file,
# every table equals the one built from runs of p that never saw V: p's V rows (forecasts below 0, so the negative
# shares and clipped scores would show them) enter no table. Two seeds each.
def test_a_pooled_runs_extra_sensors_enter_no_table(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    out = tmp_path / "runs"
    ref = run(seasonal_naive_forecaster(96), "snaive", snapshot_dir, out, tasks=tasks, context_days=(1,), run_id="ref")

    def seed_runs(model, c, sensors, tag):
        return [run(_seeded(c), model, snapshot_dir, out, tasks={s: tasks[s] for s in sensors}, context_days=(1,),
                    seed=s, run_id=f"{tag}{s}") for s in (0, 1)]

    pooled = seed_runs("m_tuned_p_pooled", -5.0, ("W", "V"), "p")
    q = seed_runs("m_tuned_q", 1.0, ("V",), "q")
    w_only = seed_runs("m_tuned_p_pooled", -5.0, ("W",), "pw")
    picks = _picks(tmp_path / "picks.csv", [("W", "m_tuned_p_pooled", True), ("V", "m_tuned_q", True),
                                            ("V", "m_tuned_p_pooled", False), ("W", "other_tuned_x", True)])
    aliases, sensors = picked_runs(picks, "m", [*pooled, *q])
    assert sensors == {str(pooled[0]): ["W"], str(pooled[1]): ["W"], str(q[0]): ["V"], str(q[1]): ["V"]}
    families = [FamilyTest("F7", "m", "1d", "snaive", "1d")]
    picked = make_report([ref, *pooled, *q], tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="picked",
                         aliases=aliases, sensors=sensors, families=families, snapshot_dir=snapshot_dir,
                         picks={"m": picks})
    clean = make_report([ref, *w_only, *q], tmp_path / "reports", ("snaive", 1), tasks=tasks, report_id="clean",
                        aliases={str(d): "m" for d in [*w_only, *q]}, families=families, snapshot_dir=snapshot_dir)

    for name in ("cells.csv", "relative.csv", "skill.csv", "dm.csv", "families.csv", "clipped_visitors.csv",
                 "seeds.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(picked / name), pd.read_csv(clean / name), obj=name)
    pd.testing.assert_frame_equal(pd.read_csv(picked / "failures.csv").drop(columns="run_id"),
                                  pd.read_csv(clean / "failures.csv").drop(columns="run_id"))
    cells = pd.read_csv(picked / "cells.csv").set_index(["model", "sensor", "context", "horizon_steps"])
    assert cells.loc[("m", "V", "1d", 24), "negative_q0.1"] == 0.0  # p's V forecasts are all below 0
    record = json.loads((picked / "report.json").read_text())
    assert record["picks"]["m"]["file"] == str(picks) and len(record["picks"]["m"]["sha256"]) == 64
    assert record["kept_sensors"] == {"p0": ["W"], "p1": ["W"], "q0": ["V"], "q1": ["V"]}


# A run that isn't a pick, and a pick of the runs' families without a run, are refused.
def test_picked_runs_refuses_unpicked_runs_and_picks_without_runs(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    out = tmp_path / "runs"
    a = run(naive_forecaster, "m_tuned_a", snapshot_dir, out, tasks=tasks, context_days=(1,), run_id="a")
    b = run(naive_forecaster, "m_tuned_b", snapshot_dir, out, tasks=tasks, context_days=(1,), run_id="b")
    picks = _picks(tmp_path / "picks.csv", [("W", "m_tuned_a", True), ("V", "m_tuned_b", False)])
    with pytest.raises(ValueError, match="IS NOT A PICK"):
        picked_runs(picks, "m", [a, b])
    picks = _picks(tmp_path / "picks2.csv", [("W", "m_tuned_a", True), ("V", "m_tuned_b", True)])
    with pytest.raises(ValueError, match="PICKS WITHOUT A RUN: \\['m_tuned_b'\\]"):
        picked_runs(picks, "m", [a])


# An origin that failed in one seed is failed in the seed average: empty metrics, counted in n_failed, never imputed
# from the other seeds.
def test_an_origin_failed_in_one_seed_is_failed_in_the_average(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    out = tmp_path / "runs"

    def fails_in_seed_1(contexts, horizon, levels, seed):
        return (_failing_forecaster if seed == 1 else naive_forecaster)(contexts, horizon, levels, seed)

    seeds = [run(fails_in_seed_1, "m_tuned_a", snapshot_dir, out, tasks=tasks, context_days=(1,), seed=s,
                 run_id=f"a{s}") for s in (0, 1)]
    records, metrics = load_runs(seeds, {str(d): "m" for d in seeds})
    first = metrics[(metrics["sensor"] == "W") & (metrics["origin"] == metrics["origin"].min())]
    assert (first["status"] == "failed").all() and first[list(METRICS)].isna().all().all()
    cell = cells(metrics, records).set_index(["sensor", "horizon_steps"]).loc[("W", 96)]
    assert cell["n_failed"] == 1 and cell["n_origins"] == 12


# Synthetic paired losses on X, with a second station or a model completely missing.
def _planned_losses():
    rng = np.random.default_rng(42)
    origins = pd.date_range("2026-08-06", periods=48, freq="6h")
    rows = [{"sensor": "X", "origin": o, "model": model, "context": "28d", "horizon_steps": 96,
             "MAE": v, "MASE": v, "QL": v}
            for model in ("a", "b") for o, v in zip(origins, rng.uniform(1, 2, len(origins)))]
    return pd.DataFrame(rows), {"a": {}, "b": {}}, FamilyTest("FX", "a", "28d", "b", "28d")


# Independent expected rows. The second row does not exist in the losses, even as a NaN.
@pytest.mark.parametrize("missing", ["model", "sensor", "context"])
def test_missing_planned_contrast_counts_in_both_holm_columns(missing):
    from benchmark.report import family_tests
    metrics, records, test = _planned_losses()
    tests = [test]
    if missing == "model":
        tests.append(FamilyTest("FX", "absent", "28d", "b", "28d"))
    if missing == "context":
        tests.append(FamilyTest("FX", "a", "1d", "b", "1d"))
    if missing == "sensor":
        metrics = pd.concat([metrics, metrics[metrics.model == "a"].assign(sensor="Y")])
    plan = pd.DataFrame([{**vars(test), "sensor": "X", "horizon_steps": 96},
                         {**vars(tests[-1]), "sensor": "Y" if missing == "sensor" else "X", "horizon_steps": 96}])
    table = family_tests(metrics, records, tests, planned=plan)
    assert len(table) == 2 and table.available.tolist() == [True, False]
    assert table.iloc[1].bandwidth == "unavailable" and table.iloc[1].note
    for suffix in ("", "_28"):
        p = table["pvalue" + suffix]
        adjusted = table["pvalue_holm" + suffix]
        assert adjusted.iloc[0] == pytest.approx(min(1, 2 * p.iloc[0]))
        assert np.isnan(p.iloc[1]) and np.isnan(adjusted.iloc[1])
        assert not table["significant_holm" + suffix].iloc[1]


# A missing second position changes the rejection decision in both directions of the lag sensitivity check.
def test_missing_row_changes_rejection_and_bad_keys_are_refused():
    from benchmark.report import correct_families
    _, _, test = _planned_losses()
    plan = pd.DataFrame([{**vars(test), "sensor": s, "horizon_steps": 96} for s in ("X", "Y")])
    raw = plan.iloc[:1].assign(pvalue=0.03, pvalue_28=0.02, note="", n_origins=48)
    result = correct_families(raw, plan)
    assert result.loc[0, "pvalue_holm"] == pytest.approx(0.06)
    assert result.loc[0, "pvalue_holm_28"] == pytest.approx(0.04)
    assert not result.loc[0, "significant_holm"] and result.loc[0, "significant_holm_28"]
    assert result.loc[0, "bandwidth"] == "depends on the bandwidth"
    assert correct_families(raw.iloc[:0], plan).bandwidth.tolist() == ["unavailable"] * 2
    partial = correct_families(raw.assign(pvalue_28=np.nan), plan)
    assert partial.loc[0, "bandwidth"] == "unavailable" and not partial.loc[0, "available"]
    for bad_plan, bad_raw in [(pd.concat([plan, plan]), raw), (plan, pd.concat([raw, raw])),
                              (plan, raw.assign(context="1d")), (plan, raw.assign(model="b", against="a"))]:
        with pytest.raises(ValueError, match="FAMILY"):
            correct_families(bad_raw, bad_plan)


# Saved synthetic run folders with 40 origins per station and two missing at the first one for plain TSFMs.
def _fx_runs(tmp_path):
    import hashlib
    from benchmark.tasks import EXTERNAL_TASKS
    snapshot = tmp_path / "external-2026-10-01"
    snapshot.mkdir()
    manifest = snapshot / MANIFEST_NAME
    manifest.write_text(json.dumps({"snapshot_id": snapshot.name}))
    rng = np.random.default_rng(42)
    runs = []
    for model in ("ag_snaive96", "chronos2", "chronos_bolt_base", "timesfm25", "tirex",
                  "toto", "moirai2_small", "chronos2+stations"):
        folder = tmp_path / model
        folder.mkdir()
        runs.append(folder)
        days = [28] if model == "ag_snaive96" else [1, 28]
        counts, groups = {}, []
        for sensor in EXTERNAL_TASKS:
            n = 38 if sensor == "DWD_MARTINRODA" and model not in ("ag_snaive96", "chronos2+stations") else 40
            origins = pd.date_range("2026-08-06", periods=n, freq="6h")
            counts[sensor] = {"valid": n, "evaluated": n, "contexts": {f"{d}d": {"ok": n} for d in days}}
            for d in days:
                values = rng.uniform(1, 2, n)
                groups.append(pd.DataFrame({"sensor": sensor, "origin": origins, "context": f"{d}d", "status": "ok",
                                            "scale": 1.0, "context_steps": d * 96, "MAE": values, "MASE": values,
                                            "RMSE": values, "QL": values, "SQL": values, "COV80": 0.75}))
        frame = pd.concat(groups, ignore_index=True)
        pd.concat([frame.assign(horizon_steps=h) for h in REPORT_STEPS]).to_csv(folder / "metrics.csv", index=False)
        frame[["sensor", "origin"]].drop_duplicates().assign(valid=True).to_csv(folder / "origins.csv", index=False)
        forecasts = frame.loc[frame.index.repeat(96), ["origin", "sensor", "context", "status"]].copy()
        forecasts["step"] = np.tile(np.arange(1, 97), len(frame))
        forecasts.assign(**{"q0.1": 0, "q0.5": 1}).to_csv(folder / "forecasts.csv.gz", index=False,
                                                         compression={"method": "gzip", "compresslevel": 1})
        record = {"model": model, "run_id": model, "period": "test", "task_set": "external", "seed": 0,
                  "settings": {}, "counts": counts, "context_days": days, "snapshot": {"id": snapshot.name,
                  "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}}
        (folder / "run.json").write_text(json.dumps(record))
    return snapshot, runs


# The CLI must emit just the complete FX family and compute all effects on paired origins.
def test_fx_cli_pairs_and_corrects_all_stations(tmp_path, monkeypatch):
    import hashlib
    import sys
    from statsmodels.stats.multitest import multipletests
    from scripts.make_report import main
    snapshot, runs = _fx_runs(tmp_path)
    root = tmp_path / "reports"
    monkeypatch.setattr(sys, "argv", ["make_report", "--fx", "--task-set", "external", "--common-origins",
                                     "--snapshot", str(snapshot), "--runs", *map(str, runs), "--out", str(root)])
    main()
    folder, = root.iterdir()
    meta = json.loads((folder / "report.json").read_text())
    manifest = folder / "family_manifest.csv"
    assert meta["fx"]["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    table = pd.read_csv(folder / "families.csv")
    keys = pd.read_csv(manifest)
    pd.testing.assert_frame_equal(table[keys.columns], keys)
    models = [r.name for r in runs[1:-1]]
    pairs = [(m, "ag_snaive96", "28d") for m in models] + [("chronos2", m, "28d") for m in models[1:]]
    pairs += [("chronos2+stations", "chronos2", c) for c in ("1d", "28d")]
    assert len(table) == 39 and set(table.family) == {"FX"} and table.available.all()
    assert (table.context == table.against_context).all() and (table.horizon_steps == 96).all()
    for station in ("DWD_MARTINRODA", "DWD_SCHMUECKE", "DWD_NEUHAUS"):
        part = table[table.sensor == station]
        assert list(zip(part.model, part.against, part.context)) == pairs
        full, limited = [pd.read_csv(r / "origins.csv").query("sensor == @station and valid") for r in runs[:2]]
        assert (part.n_origins == len(limited)).all()
        if station == "DWD_MARTINRODA":
            assert len(limited) < len(full)
        assert (part.lags == np.ceil(len(limited) ** (1 / 3))).all() and (part.lags_28 == 28).all()
    assert table.MASE_difference_low_block7.notna().all()
    for suffix in ("", "_28"):
        adjusted = multipletests(table["pvalue" + suffix], method="holm")[1]
        np.testing.assert_allclose(table["pvalue_holm" + suffix], adjusted, rtol=1e-10)
    summary = (folder / "summary.md").read_text()
    assert "Deutscher Wetterdienst" in summary and "exploratory" in summary and "solar" in summary


# Reject conflicting modes before loading any runs.
def test_fx_refuses_conflicting_options(monkeypatch, capsys):
    import sys
    from scripts.make_report import main
    base = ["make_report", "--fx", "--snapshot", "x", "--runs", "x", "--out", "y"]
    for args in [[], ["--task-set", "external"], ["--task-set", "external", "--common-origins",
                 "--test", "FX", "a@28d", "b@28d"], ["--task-set", "external", "--common-origins", "--as", "a", "b"],
                 ["--task-set", "external", "--common-origins", "--picks", "a", "b", "c"]]:
        monkeypatch.setattr(sys, "argv", base + args)
        with pytest.raises(SystemExit):
            main()
        assert "error: --fx requires" in capsys.readouterr().err


# Even matching snapshot IDs do not authorize a different manifest or a validation-only run.
def test_fx_rejects_bad_inputs_and_incomplete_contexts(tmp_path):
    from benchmark.tasks import EXTERNAL_TASKS
    snapshot, runs = _fx_runs(tmp_path)
    def report():
        make_report(runs, tmp_path / "out", ("ag_snaive96", 28), tasks=EXTERNAL_TASKS, common=True,
                    snapshot_dir=snapshot, fx=True)
    file = snapshot / MANIFEST_NAME
    original = file.read_bytes()
    file.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="MANIFEST"):
        report()
    file.write_bytes(original)
    for directory in runs:
        file = directory / "run.json"
        file.write_text(json.dumps({**json.loads(file.read_text()), "period": "validation"}))
    with pytest.raises(ValueError, match="FX REQUIRES EXTERNAL TEST RUNS"):
        report()
    for directory in runs:
        file = directory / "run.json"
        file.write_text(json.dumps({**json.loads(file.read_text()), "period": "test"}))
    metrics = runs[1] / "metrics.csv"
    rows = pd.read_csv(metrics)
    rows.iloc[1:].to_csv(metrics, index=False)
    with pytest.raises(ValueError, match="GRID"):
        report()


# Use the public writer so the guards run before any table can be published.
def _fx_report(snapshot, runs, root):
    from benchmark.tasks import EXTERNAL_TASKS
    return make_report(runs, root, ("ag_snaive96", 28), tasks=EXTERNAL_TASKS, common=True,
                       snapshot_dir=snapshot, fx=True)


# Identically shifted inputs still pair perfectly. Check both the test calendar and the independent ledger.
@pytest.mark.parametrize("shift,move_ledger", [("-28d", True), ("1h", True), ("6h", False)])
def test_fx_refuses_origins_outside_calendar_or_ledger(tmp_path, shift, move_ledger):
    snapshot, runs = _fx_runs(tmp_path)
    for folder in runs:
        for name in (["metrics.csv", "origins.csv"] if move_ledger else ["metrics.csv"]):
            file = folder / name
            rows = pd.read_csv(file, parse_dates=["origin"])
            rows["origin"] += pd.Timedelta(shift)
            rows.to_csv(file, index=False)
    with pytest.raises(ValueError, match="FX ORIGIN"):
        _fx_report(snapshot, runs, tmp_path / "out")
    assert not (tmp_path / "out").exists()


# A matching set of timestamps must not hide a duplicate ledger entry or a conflicting saved window.
def test_fx_refuses_duplicate_ledger_and_wrong_declared_window(tmp_path):
    snapshot, runs = _fx_runs(tmp_path)
    ledger = runs[1] / "origins.csv"
    original = ledger.read_bytes()
    ledger.write_bytes(original + original.splitlines(keepends=True)[1])
    with pytest.raises(ValueError, match="FX ORIGIN LEDGER"):
        _fx_report(snapshot, runs, tmp_path / "out")
    ledger.write_bytes(original)
    path = runs[1] / "run.json"
    record = json.loads(path.read_text())
    record["tasks"] = {"DWD_MARTINRODA": {"test_start": "2026-07-09", "test_end": "2026-08-06"}}
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="FX ORIGIN WINDOW"):
        _fx_report(snapshot, runs, tmp_path / "out")


# A valid short seasonal-naive run cannot supply the fixed denominator for relative scores.
def test_fx_requires_reference_at_28_days(tmp_path):
    snapshot, runs = _fx_runs(tmp_path)
    ref = runs[0]
    record = json.loads((ref / "run.json").read_text())
    record["context_days"] = [7]
    for count in record["counts"].values():
        count["contexts"]["7d"] = count["contexts"].pop("28d")
    (ref / "run.json").write_text(json.dumps(record))
    for name in ("metrics.csv", "forecasts.csv.gz"):
        rows = pd.read_csv(ref / name)
        rows["context"] = "7d"
        if name == "metrics.csv":
            rows["context_steps"] = 7 * 96
        rows.to_csv(ref / name, index=False)
    with pytest.raises(ValueError, match="FX.*ag_snaive96.*28d"):
        _fx_report(snapshot, runs, tmp_path / "out")


# A result from another population, snapshot or split must never affect this family's Holm positions.
def test_planned_family_checks_the_full_statistical_identity():
    from benchmark.report import correct_families, fx_plan
    _, plan = fx_plan()
    raw = plan.iloc[:1].assign(pvalue=0.0001, pvalue_28=0.0001, n_origins=48, note="")
    for field, wrong in [("period", "validation"), ("population", "SensBee"), ("snapshot_id", "external-later")]:
        for bad in (raw.assign(**{field: wrong}), raw.drop(columns=field)):
            with pytest.raises(ValueError, match="FAMILY"):
                correct_families(bad, plan)
        with pytest.raises(ValueError, match="FAMILY"):
            correct_families(raw, plan.drop(columns=field))
    result = correct_families(raw, plan)
    pd.testing.assert_frame_equal(result[plan.columns], plan)
    assert result.available.sum() == 1 and result.loc[0, "pvalue_holm"] == pytest.approx(0.0039)


# Derive result scope from the records. Never relabel a validation comparison from the planned test keys.
def test_planned_family_uses_run_provenance():
    from benchmark.report import family_tests
    metrics, records, test = _planned_losses()
    plan = pd.DataFrame([{**vars(test), "sensor": "X", "horizon_steps": 96, "population": "DWD",
                          "snapshot_id": "external-2026-10-01", "period": "test"}])
    for r in records.values():
        r.update(task_set="external", snapshot={"id": "external-2026-10-01"}, period="validation")
    with pytest.raises(ValueError, match="UNEXPECTED FAMILY"):
        family_tests(metrics, records, [test], planned=plan)
    records["a"]["period"] = "test"
    with pytest.raises(ValueError, match="MIXED FAMILY"):
        family_tests(metrics, records, [test], planned=plan)
    assert not family_tests(metrics, {}, [test], planned=plan).available.any()


# Model-specific gaps must not silently discard origins from other, complete pairs.
def test_fx_refuses_pair_larger_than_global_intersection(tmp_path):
    snapshot, runs = _fx_runs(tmp_path)
    folder = runs[2]
    for name in ("metrics.csv", "origins.csv", "forecasts.csv.gz"):
        file = folder / name
        rows = pd.read_csv(file, parse_dates=["origin"])
        rows.loc[rows.origin == rows.origin.min(), "origin"] = pd.Timestamp("2026-08-20")
        rows.to_csv(file, index=False)
    with pytest.raises(ValueError, match="FX COMMON GRID DIFFERS FROM PAIR"):
        _fx_report(snapshot, runs, tmp_path / "out")


# A station missing from one run must disappear from descriptive tables but keep all planned tests.
def test_fx_retains_missing_station_only_in_planned_comparisons(tmp_path):
    snapshot, runs = _fx_runs(tmp_path)
    missing = "DWD_NEUHAUS"
    folder = runs[-1]
    record = json.loads((folder / "run.json").read_text())
    del record["counts"][missing]
    (folder / "run.json").write_text(json.dumps(record))
    for name in ("metrics.csv", "origins.csv", "forecasts.csv.gz"):
        rows = pd.read_csv(folder / name)
        rows[rows.sensor != missing].to_csv(folder / name, index=False)
    report = _fx_report(snapshot, runs, tmp_path / "out")
    assert missing not in set(pd.read_csv(report / "cells.csv").sensor)
    table = pd.read_csv(report / "families.csv")
    absent = table[table.sensor == missing]
    assert len(table) == 39 and len(absent) == 13 and table.available.sum() == 26
    assert (absent.n_origins == 0).all() and (absent.bandwidth == "unavailable").all()
    assert not absent[["significant_holm", "significant_holm_28"]].any().any()
    assert json.loads((report / "report.json").read_text())["fx"]["unavailable"] == 13


# HAC depends on adjacent losses. Shuffling saved rows must not change either bandwidth's test.
def test_fx_orders_losses_by_origin_before_dm(tmp_path):
    snapshot, runs = _fx_runs(tmp_path)
    ordered = _fx_report(snapshot, runs, tmp_path / "ordered")
    for folder in runs:
        path = folder / "metrics.csv"
        rows = pd.read_csv(path, float_precision="round_trip")
        rows.sample(frac=1, random_state=5).to_csv(path, index=False)
    shuffled = _fx_report(snapshot, runs, tmp_path / "shuffled")
    for name in ("families.csv", "dm.csv", "dm_base.csv"):
        assert (ordered / name).read_bytes() == (shuffled / name).read_bytes()


# Even when the loss grid is complete, the FX design excludes oracles and strided runs.
@pytest.mark.parametrize("change", [{"origin_stride": 2}, {"covariates": {"oracle": True}}])
def test_fx_refuses_strided_or_oracle_runs(tmp_path, change):
    snapshot, runs = _fx_runs(tmp_path)
    path = runs[-1] / "run.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    with pytest.raises(ValueError, match="INVALID FX RUN"):
        _fx_report(snapshot, runs, tmp_path / "out")


# A perfect comparator has no relative MASE denominator. The signed difference remains meaningful.
def test_zero_comparator_keeps_absolute_mase_difference():
    from benchmark.report import family_tests
    metrics, records, test = _planned_losses()
    metrics.loc[metrics.model == "b", "MASE"] = 0.0
    row = family_tests(metrics, records, [test]).iloc[0]
    assert np.isnan(row.MASE_relative_difference)
    assert row.MASE_difference == pytest.approx(metrics.loc[metrics.model == "a", "MASE"].mean())


# Primary test on 60 origins: its own Holm correction, the verdict from it alone, and its interval of the MASE effect.
def test_family_tests_report_the_primary_ewc_verdict():
    from benchmark.inference import ewc, verdict
    from benchmark.report import family_tests
    origins = pd.date_range("2026-08-06", periods=60, freq="6h")
    wave = np.sin(np.arange(60) / 3) / 5
    mae = {"ref": np.full(60, 2.), "good": 1.7 + wave, "bad": 2.3 + wave, "level": 2.02 + wave}
    metrics = pd.concat([pd.DataFrame(dict(model=m, sensor="W", context="28d", horizon_steps=96, origin=origins, MAE=v,
                                           QL=v, MASE=v / 4)) for m, v in mae.items()], ignore_index=True)
    table = family_tests(metrics, {m: {"model_params": {}} for m in mae},
                         [FamilyTest("F1", m, "28d", "ref", "28d") for m in ("good", "bad", "level")])
    raw = [ewc(pd.Series(mae[m], origins), pd.Series(mae["ref"], origins)) for m in table.model]
    assert table.pvalue_ewc.tolist() == [r["pvalue"] for r in raw]
    adjusted, significant = holm(table.pvalue_ewc)
    assert table.pvalue_holm_ewc.tolist() == adjusted.tolist() and adjusted[0] > raw[0]["pvalue"]
    assert table.verdict.tolist() == [verdict(s, r["mean"], True) for s, r in zip(significant, raw)] == [
        "robust favorable", "robust contrary", "inconclusive"]
    assert table[["MASE_difference_low_ewc", "MASE_difference_high_ewc"]].to_numpy().ravel().tolist() == pytest.approx(
        [r[k] / 4 for r in raw for k in ("low", "high")])


# The three correction columns are independent. EWC alone decides the verdict, also where the lag settings disagree.
def test_the_verdict_ignores_the_two_lag_settings():
    from benchmark.report import correct_families, fx_plan
    _, plan = fx_plan()
    raw = plan.iloc[:3].assign(pvalue=[1e-5, .9, 1e-5], pvalue_28=[1e-5, .9, 1e-5], pvalue_ewc=[.9, 1e-5, np.nan],
                               mean_loss_difference=[-1., 1., -1.], n_origins=48, note="")
    result = correct_families(raw, plan)
    assert result.verdict[:3].tolist() == ["inconclusive", "robust contrary", "incomplete"]
    assert result.bandwidth[:3].tolist() == ["robust", "not significant", "robust"]
    assert result.verdict[3:].eq("incomplete").all() and result.loc[1, "pvalue_holm_ewc"] == pytest.approx(39e-5)


# The planned January positions follow the sensors that have a task, never the runs that happen to exist.
@pytest.mark.parametrize("halls, sizes", [
    (("EISHALLE", "SCHWIMMHALLE"), {"F1": 30, "F2": 25, "F3": 15, "F4": 2, "F4c": 4, "F5": 4, "F6": 6, "F6-DT": 6,
                                    "F6-S": 6, "F7": 5}),
    (("SCHWIMMHALLE",), {"F1": 24, "F2": 20, "F3": 12, "F4": 1, "F4c": 2, "F5": 2, "F6": 6, "F6-DT": 6, "F6-S": 6,
                         "F7": 4})])
def test_the_january_plan_has_the_protocol_family_sizes(halls, sizes):
    from benchmark.report import january_plan
    from benchmark.tasks import TASKS
    roster = {name: task for name, task in TASKS.items() if task.kind == "regular" or name in halls}
    _, plan = january_plan(roster, "sensbee-2027-01-04")
    assert plan.groupby("family").size().to_dict() == sizes and not plan.duplicated().any()
    trained = plan[(plan.family == "F3") & plan.against.str.endswith("_tuned")].set_index("sensor").against
    assert trained.to_dict() == {name: "ag_patchtst_tuned" if task.kind == "regular" else "ag_direct_tabular_tuned"
                                 for name, task in roster.items()}


# Real harness files with a point-only LLM, on a synthetic station and hall with 61 eligible issues each over 16 days
# (EWC needs 14).
# Every model and context forecasts something else: the reference yesterday, Chronos-2 the mean of its context, the LLM
# the last value.
@pytest.fixture
def f4_runs(tmp_path, monkeypatch):
    from benchmark import report, runner
    from benchmark.models import CHRONOS2, MISTRAL_7B
    from benchmark.models.llmtime_models import llmtime_forecaster

    monkeypatch.setattr(report, "JANUARY_LLM_SENSORS", ("W", "V"))
    monkeypatch.setattr(runner, "git_state", lambda: dict(repo="sensbee_nvp", dirty=False, commit="a" * 40))
    monkeypatch.setitem(globals(), "TIMES", pd.date_range("2026-01-01", "2026-02-15", freq="15min", inclusive="left"))
    visitors = np.random.default_rng(0).integers(0, 50, len(TIMES)).astype(float)
    directory, _ = _snapshot(tmp_path, visitors=visitors)
    tasks = {"W": SensorTask("temperature", "AVG", "regular", "2026-01-30", "2026-02-15"),
             "V": SensorTask("visitors_total", "MAX", "visitors", "2026-01-30", "2026-02-15")}
    root = tmp_path / "runs"

    def mean_forecaster(contexts, horizon, levels, seed):
        return np.stack([np.full((horizon, len(levels)), c.mean()) for c in contexts]), ["ok"] * len(contexts)
    ref = run(seasonal_naive_forecaster(96), "ag_snaive96", directory, root, tasks=tasks, context_days=(28,),
              model_params=dict(point_only=False, model="SeasonalNaive", hyperparameters=dict(seasonal_period=96)))
    c2 = run(mean_forecaster, "chronos2", directory, root, tasks=tasks, context_days=(14, 28),
             model_params=dict(point_only=False, model_id=CHRONOS2[0], revision=CHRONOS2[1], cross_learning=False))

    # All but one origin return genuine last-value fallback, or one failed origin if requested.
    def make(stride, fail=False, bad_fallback=False):
        params = llmtime_forecaster(*MISTRAL_7B, complete=lambda **kw: [])[1]
        params["device_backend"] = "cuda"

        def predict(contexts, horizon, levels, seed):
            values, _ = naive_forecaster(contexts, horizon, levels, seed)
            if bad_fallback:
                values[0] += 1
            if fail:
                values[0] = np.nan
            return values, ["fallback"] * len(contexts)

        llm = run(predict, "llmtime_mistral7b", directory, root, tasks=tasks, context_days=(14,),
                  origin_stride=stride, model_params=params)
        calendar = tmp_path / "selected.csv"
        pd.concat([pd.DataFrame({"sensor": sensor, "valid_position": range(0, 61, stride),
                                 "origin_utc": pd.date_range("2026-01-30", periods=61, freq="6h")[::stride]})
                   for sensor in tasks]).to_csv(calendar, index=False, date_format="%Y-%m-%dT%H:%M:%S.%f")
        families = default_families({"chronos2", "llmtime_mistral7b"}, ("ag_snaive96", 28),
                                    {"chronos2": (28,)}, {"llmtime_mistral7b": (14,)})
        return dict(run_dirs=[ref, c2, llm], out_root=tmp_path / "reports", reference=("ag_snaive96", 28),
                    tasks=tasks, snapshot_dir=directory, families=families, f4_calendar=calendar)
    return make


# The formal contrast uses only 28 d Chronos. The paired table also carries 14 d and yesterday.
# The expected losses come straight from the metrics files of the runs.
@pytest.mark.parametrize("stride,failed", [(1, False), (2, False), (2, True)])
def test_f4_uses_only_its_locked_calendar(f4_runs, stride, failed):
    from benchmark.inference import ewc
    options = f4_runs(stride, failed)
    report = make_report(**options)
    family = pd.read_csv(report / "families.csv").set_index(["family", "sensor"]).sort_index()
    assert family.index.is_unique
    assert family.loc["F1"].n_origins.eq(61).all() and family.loc["F4"].n_origins.eq(len(range(0, 61, stride))).all()
    assert family.loc["F4"].context.eq("28d").all()
    assert set(family.index) == {(f, s) for f in ("F1", "F4") for s in ("V", "W")}
    paired = pd.read_csv(report / "f4_paired.csv")
    origins = pd.date_range("2026-01-30", periods=61, freq="6h")[::stride]
    source = pd.concat([pd.read_csv(folder / "metrics.csv", parse_dates=["origin"]).assign(model=model)
                        for folder, model in zip(options["run_dirs"], ("ag_snaive96", "chronos2", "llmtime_mistral7b"))])
    source = source[(source.horizon_steps == 96) & source.origin.isin(origins)].set_index(
        ["model", "context", "sensor", "origin"]).sort_index()
    rows = paired[paired.horizon_steps == 96].set_index(["model", "context", "sensor"]).sort_index()
    expected = source.groupby(level=[0, 1, 2]).MAE.mean()  # leaves the failed origins out, as the table does
    pd.testing.assert_series_equal(rows.MAE, expected)
    assert expected.groupby(level="sensor").nunique().eq(4).all()  # no two models or contexts share a loss
    assert set(zip(paired.model, paired.context)) == {("chronos2", "14d"), ("chronos2", "28d"),
                                                       ("ag_snaive96", "28d"), ("llmtime_mistral7b", "14d")}
    assert (paired.n_origins + paired.n_failed).eq(len(range(0, 61, stride))).all()
    assert paired[paired.model == "llmtime_mistral7b"].n_failed.eq(int(failed)).all()
    assert paired[paired.model == "llmtime_mistral7b"].COV80.isna().all()
    own, other = source.loc[("chronos2", "28d")], source.loc[("llmtime_mistral7b", "14d")]
    if failed:
        assert family.loc["F4"][["MASE_difference", "pvalue_holm_ewc"]].isna().all(axis=None)
    else:
        effect = own.MASE.groupby("sensor").mean() - other.MASE.groupby("sensor").mean()
        assert family.loc["F4"].MASE_difference.to_numpy() == pytest.approx(effect.to_numpy())
        raw = pd.Series([ewc(own.MAE[s], other.MAE[s])["pvalue"] for s in ("V", "W")])
        assert raw.notna().all() and family.loc["F4"].pvalue_ewc.to_numpy() == pytest.approx(raw.to_numpy())
        assert family.loc["F4"].pvalue_holm_ewc.to_numpy() == pytest.approx(holm(raw)[0].to_numpy())
    assert json.loads((report / "report.json").read_text())["f4"]["stride"] == stride


# A plausible subset still fails when a source, its key grid or the prescribed positions change.
@pytest.mark.parametrize("change", ["missing", "extra", "scale", "calendar", "stride", "forecast", "seed", "origin", "wrong_position",
                                    "wrong_context", "task", "fallback", "alias"])
def test_f4_refuses_an_altered_pair(f4_runs, change):
    options = f4_runs(2, bad_fallback=change == "fallback")
    folder = options["run_dirs"][-1]
    if change in ("missing", "extra", "scale"):
        data = pd.read_csv(folder / "metrics.csv")
        if change == "missing":
            data = data.iloc[3:]
        elif change == "extra":
            data = pd.concat([data, data.iloc[:3]])
        else:
            data.loc[0, "scale"] *= 2
        data.to_csv(folder / "metrics.csv", index=False)
    elif change == "calendar":
        path = options["f4_calendar"]
        path.write_text(path.read_text().replace("W,2,", "W,3,"))
    elif change == "task":
        path = folder / "run.json"
        record = json.loads(path.read_text())
        record["tasks"]["W"]["test_start"] = "2026-01-31"
        path.write_text(json.dumps(record))
    elif change == "alias":
        options["aliases"] = {str(folder): "other"}
        options["f4_calendar"] = None
    elif change == "fallback":
        pass  # The forged fallback has internally consistent metrics and forecast hashes.
    elif change == "origin":
        path = folder / "origins.csv"
        path.write_text(path.read_text().replace(",True,ok,", ",False,excluded,", 1))
    elif change == "wrong_position":
        options["families"].append(FamilyTest("F4", "chronos2", "14d", "llmtime_mistral7b", "14d"))
    elif change == "wrong_context":
        path = folder / "run.json"
        record = json.loads(path.read_text())
        record["counts"]["W"]["evaluated"] += 1
        path.write_text(json.dumps(record))
    elif change == "forecast":
        with (folder / "forecasts.csv.gz").open("ab") as stream:
            stream.write(b"changed")
    else:
        path = folder / "run.json"
        record = json.loads(path.read_text())
        record["origin_stride" if change == "stride" else "seed"] = 1
        path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="F4|GRID|SCALE"):
        make_report(**options)
    assert not options["out_root"].exists()
