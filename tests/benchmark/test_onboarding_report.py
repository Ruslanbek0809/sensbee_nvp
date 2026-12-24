# Synthetic stored results exercise pairing and reporting without running any models.
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmark import onboarding
from benchmark.tasks import SensorTask

DAYS = (1, 2, 3, 4, 5, 7, 10, 14, 28)
PLAIN = ("chronos2", "chronos_bolt_base", "timesfm25", "tirex", "moirai2_small")
MASK = "mask0_chronos2_t0.3+cal_open"
RECENT = "mask0_chronos2_recent_t0.3"
ORIGINS = pd.date_range("2026-02-01", periods=3, freq="6h")


# A positive result must persist through day 28. Even a single unknown point prevents a claim.
def test_crossover_requires_complete_positive_suffix() -> None:
    scores = dict.fromkeys(DAYS, 0.1)
    assert onboarding.crossover(scores) == "1"
    scores[4] = -0.3
    assert onboarding.crossover(scores) == "5"
    scores[14] = 0
    assert onboarding.crossover(scores) == "28"
    scores[28] = -0.1
    assert onboarding.crossover(scores) == "never"
    scores[4] = np.nan
    assert onboarding.crossover(scores) == "unavailable"
    del scores[4]
    assert onboarding.crossover(scores) == "unavailable"


# Two stations retain different numbers of origins. Only the 10-day TiRex run loses the last A origin.
def _inputs(hall: bool = False) -> tuple:
    tasks, records, metrics, predictions = {}, {}, [], []
    for sensor in (["H"] if hall else ["A", "B"]):
        tasks[sensor] = SensorTask("target", "AVG", "visitors" if hall else "regular", "2026-02-01", "2026-02-03")
        extras = ("chronos2+cal", "chronos2+cal_open", MASK) if hall else ("chronos2+sun", "chronos2+stations")
        grid = {model: DAYS for model in (*PLAIN, *extras)}
        grid.update(ag_naive=[28], ag_snaive96=[28])
        if hall:
            grid.update({RECENT: [28], "ag_savg672": [28], "ag_snaive672": [14]})
        for model, days in grid.items():
            records[model] = {"model_params": {"point_only": model == "ag_savg672"}}
            for day in days:
                short = (sensor == "A" and model == "tirex" and day == 10) or model == "ag_snaive672"
                for i, origin in enumerate(ORIGINS[:2 if short else 3]):
                    key = (sensor, model, f"{day}d", origin, "ok", f"{model}-{day}")
                    error = 1 if sensor == "A" else 3
                    for h in (4, 24, 96):
                        loss = {"ag_snaive96": 4, "ag_naive": 2 if h == 4 else 4}.get(model, error)
                        metrics.append((*key, h, loss, loss, loss, 2 * loss, 2 * loss, 1.0))
                    predictions.extend((*key, step, 0, error, -1, -0.1 if step == 1 else 1)
                                       for step in range(1, 97))
    cols = ["sensor", "model", "context", "origin", "status", "run_id"]
    return (tasks, records,
            pd.DataFrame(metrics, columns=cols + ["horizon_steps", "MAE", "RMSE", "MASE", "QL", "SQL", "COV80"]).assign(scale=1.0),
            pd.DataFrame(predictions, columns=cols + ["step", "y", "q0.5", "q0.1", "q0.9"]))


# Paired origins are sensor-local, lead MAE is equally weighted, and ties go to the daily comparator.
def test_paired_skill_and_lead_weights() -> None:
    cells, crosses, leads, audit = onboarding.tables(Path("."), *_inputs())
    assert len(cells) == 2 * (7 * 9 + 2) * 3 and len(crosses) == 7 * 3
    assert len(leads) == 11 * 96 and (leads.MAE == 2).all() and (leads.n_origins == 5).all()
    row = cells.query("sensor == 'A' and model == 'chronos2' and days == 3").set_index("horizon_steps")
    assert row.loc[4, "n_origins"] == 2 and row.loc[4, "n_excluded"] == 1
    assert row.loc[4, "better"] == "ag_naive" and row.loc[24, "better"] == "ag_snaive96"
    assert row.loc[4, "skill_better"] == pytest.approx(1 - np.sqrt(0.5 * 1.5))
    assert row.loc[4, "skill_daily"] == row.loc[4, "skill_SQL_daily"] == pytest.approx(1 - np.sqrt(3) / 4)
    assert row.loc[4, "ci_low"] == row.loc[4, "ci_high"] == -1 and row.loc[4, "excludes_zero"]
    assert audit["A"]["paired"] == [o.isoformat() for o in ORIGINS[:2]]
    assert row.loc[4, "run_id"] == "chronos2-3"


# Opening slots are shared across histories. A short weekly reference cannot shrink the map.
def test_open_coverage_and_reference_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    tasks, records, metrics, forecasts = _inputs(hall=True)
    opened = forecasts[["sensor", "origin", "step"]].drop_duplicates()
    monkeypatch.setattr(onboarding, "open_slots", lambda *args: opened.assign(open=opened.step <= 2))
    cells, crosses, _, _ = onboarding.tables(Path("."), tasks, records, metrics, forecasts)
    assert (cells.n_origins == 3).all()
    assert cells.query("model == 'ag_snaive672'").MASE.isna().all()
    assert cells.query("model == 'ag_savg672'")[["SQL", "QL", "COV80"]].isna().all().all()
    mask = cells[cells.model == MASK]
    assert len(mask) == 27 and (mask.COV80 == 0.5).all() and (mask.n_open_steps == 6).all()
    assert MASK in set(crosses.model) and RECENT not in set(crosses.model)
    assert len(cells[cells.model == RECENT]) == 3


# A failure may not silently improve a model's skill or change the denominator for another recipe.
def test_unavailable_failure_and_missing_recipe() -> None:
    tasks, records, metrics, forecasts = _inputs()
    for frame in (metrics, forecasts):
        frame.loc[(frame.sensor == "A") & (frame.model == "chronos2") & (frame.context == "1d") &
                  (frame.origin == ORIGINS[1]), "status"] = "failed"
    cells, crosses, leads, _ = onboarding.tables(Path("."), tasks, records, metrics, forecasts)
    cell = cells.query("model == 'chronos2' and days == 1")
    assert cell.skill_better.isna().all() and cell.n_failed.sum() == 3
    assert (crosses.query("model == 'chronos2'").d_star == "unavailable").all()
    assert leads.query("model == 'chronos2' and days == 1").MAE.isna().all()
    with pytest.raises(ValueError, match="moirai2_small"):
        onboarding.tables(Path("."), tasks, records, metrics[metrics.model != "moirai2_small"], forecasts)


# Two independent report directories must be byte-identical even when stored rows arrive in reverse order.
def test_artifacts_replay(tmp_path: Path) -> None:
    tasks, records, metrics, forecasts = _inputs()
    folders = []
    for order in (1, -1):
        output = onboarding.tables(tmp_path, tasks, records, metrics.iloc[::order], forecasts.iloc[::order])
        folders.append(onboarding.write_report(tmp_path, "external", {}, {"demo": {"sha256": "abc"}}, *output))
    a, b = folders
    assert a != b and {f.name for f in a.iterdir()} == {
        "map.csv", "crossover.csv", "lead_curve.csv", "summary.md", "report.json"}
    for f in a.iterdir():
        assert f.read_bytes() == (b / f.name).read_bytes()
    meta = json.loads((a / "report.json").read_text())
    assert meta["inputs"]["demo"]["sha256"] == "abc"
    assert meta["outputs"]["map.csv"] == hashlib.sha256((a / "map.csv").read_bytes()).hexdigest()


# Exercise CLI dispatch and the five files. Input validation is exercised separately against disk fixtures.
def test_cli_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from unittest.mock import patch

    from scripts import onboarding_report as cli

    tasks, records, metrics, forecasts = _inputs()
    monkeypatch.setattr(sys, "argv", ["onboarding_report", "--task-set", "external", "--runs", "one", "two",
                                     "--snapshot", "dwd", "--out", str(tmp_path)])
    with patch.object(cli, "load_inputs", autospec=True, return_value=(records, metrics, forecasts, {})) as load, \
            patch.object(cli, "task_set", autospec=True, return_value=(tasks, {})):
        cli.main()
        load.assert_called_once_with([Path("one"), Path("two")], Path("dwd"), "external", None)
    report, = tmp_path.iterdir()
    assert json.loads((report / "report.json").read_text())["task_set"] == "external"
    assert pd.read_csv(report / "lead_curve.csv").unit.unique().tolist() == ["°C"]
    assert "Based on data from Deutscher Wetterdienst, averaged over individual values (CC BY 4.0)." in (
        report / "summary.md").read_text()


# A zero comparator mean precludes skill. Undefined scale suppresses scaled scores but leaves MAE intact.
def test_undefined_scale_zero_reference_and_clipping() -> None:
    tasks, records, metrics, forecasts = _inputs()
    metrics.loc[(metrics.model == "ag_naive") & (metrics.sensor == "A") & (metrics.horizon_steps == 4), "MASE"] = 0
    metrics.loc[(metrics.sensor == "B") & (metrics.origin == ORIGINS[-1]), ["scale", "MASE", "SQL"]] = np.nan
    cells, crosses, _, _ = onboarding.tables(Path("."), tasks, records, metrics, forecasts)
    a = cells.query("sensor == 'A' and model == 'chronos2' and horizon_steps == 4")
    b = cells.query("sensor == 'B' and model == 'chronos2'")
    assert a.ratio_better.isna().all() and (a.ratio_daily == 0.25).all()
    assert b.MASE.isna().all() and (b.MAE == 3).all() and (b.n_undefined_scale == 1).all()
    assert cells.skill_daily.isna().all() and (crosses.d_star == "unavailable").all()
    assert onboarding._skill(pd.Series([0.0, 4])) == pytest.approx(0.8)


# A verified source with no eligible origins is evidence of missingness, unlike a missing run.
def test_empty_source_and_unavailable_halls(tmp_path: Path) -> None:
    tasks, records, metrics, forecasts = _inputs()
    records["chronos2"]["empty_cells"] = {("A", "3d"): "empty-run"}
    metrics = metrics.query("sensor != 'A' or model != 'chronos2' or context != '3d'")
    forecasts = forecasts.query("sensor != 'A' or model != 'chronos2' or context != '3d'")
    output = onboarding.tables(tmp_path, tasks, records, metrics, forecasts)
    cells, crosses, leads, _ = output
    assert (cells.query("sensor == 'A'").n_origins == 0).all()
    assert (crosses.d_star == "unavailable").all() and leads.MAE.isna().all()
    assert cells.query("sensor == 'A' and model == 'chronos2' and days == 3").run_id.eq("empty-run").all()
    notes = {"H": {"status": "not reopened"}}
    path = onboarding.write_report(tmp_path, "january", notes, {}, *output)
    assert "H unavailable (not reopened)" in (path / "summary.md").read_text()
    assert "Deutscher Wetterdienst" not in (path / "summary.md").read_text()
    assert json.loads((path / "report.json").read_text())["task_notes"] == notes


# Count raw negatives on every paired step, including closed slots. Failed and partial cells stay unavailable.
@pytest.mark.parametrize("hall", [False, True])
def test_raw_negative_shares_per_paired_prefix(hall: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    tasks, records, metrics, forecasts = _inputs(hall)
    if hall:
        slots = forecasts[["sensor", "origin", "step"]].drop_duplicates()
        monkeypatch.setattr(onboarding, "open_slots", lambda *args: slots.assign(open=slots.step <= 2))
    for frame in (metrics, forecasts):
        failed = (frame.model == "chronos2") & (frame.context == "1d") & (frame.origin == ORIGINS[1])
        frame.loc[failed, "status"] = "failed"
    # Only the first origin has negatives on steps 3, 5 and 25. A's excluded origin is entirely negative.
    forecasts[["q0.1", "q0.5", "q0.9"]] = 0.0
    first = forecasts.origin == ORIGINS[0]
    forecasts.loc[first & forecasts.step.isin([3, 5, 25]), "q0.1"] = -2
    forecasts.loc[first & forecasts.step.isin([5, 25]), "q0.5"] = -1
    forecasts.loc[(forecasts.sensor == "A") & (forecasts.origin == ORIGINS[-1]), ["q0.1", "q0.5"]] = -1
    point = forecasts.model == "ag_savg672"
    forecasts.loc[point, ["q0.1", "q0.5", "q0.9"]] = 0.0
    forecasts.loc[forecasts.status == "failed", ["q0.1", "q0.5", "q0.9"]] = np.nan
    cells, _, _, _ = onboarding.tables(Path("."), tasks, records, metrics, forecasts)
    for _, row in cells.iterrows():
        if row.model == "ag_snaive672" or (row.model == "chronos2" and row.days == 1):
            assert pd.isna(row["negative_q0.1"]) and pd.isna(row["negative_q0.5"])
            continue
        steps = row.horizon_steps
        total = steps * (2 if row.sensor == "A" else 3)
        count = {4: 1, 24: 2, 96: 3}[steps]
        assert row["negative_q0.1"] == pytest.approx(0 if row.point_only else count / total)
        assert row["negative_q0.5"] == pytest.approx(0 if row.point_only else (count - 1) / total)
