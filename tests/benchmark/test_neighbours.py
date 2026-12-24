# Hand-check the neighbour reports on synthetic paired calendars and deciles.
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmark import runner, tasks
from benchmark.neighbour_inputs import Cell
from scripts import make_report

pytest.importorskip("statsmodels")
from scipy.stats import t  # noqa: E402

from benchmark import neighbours as n  # noqa: E402


# Include a missing Berlin day, a failed-origin option and a missed interval on every last step.
def cell(name: str, losses: np.ndarray, failed: bool = False) -> Cell:
    origins = pd.date_range("2026-08-06 18:00", periods=max(13, len(losses) + 4), freq="6h").delete(slice(9, 13))[:len(losses)]
    status = np.full(len(losses), "ok", dtype=object)
    if failed:
        status[0] = "failed"
    metrics = pd.DataFrame(dict(origin=origins.repeat(3), horizon_steps=np.tile([4, 24, 96], len(origins)),
                                status=status.repeat(3), metric_line=np.arange(2, 2 + 3 * len(origins)), scale=1.,
                                context="28d", context_steps=2688))
    for key in ("MASE", "MAE", "RMSE", "SQL", "QL"):
        metrics[key] = losses.repeat(3)
    metrics["COV80"] = np.where(metrics.horizon_steps == 96, 95 / 96, 1.)
    steps = np.tile(np.arange(1, 97), len(origins))
    f = pd.DataFrame(dict(origin=origins.repeat(96), step=steps, status=status.repeat(96), y=0.))
    f["q0.1"], f["q0.5"], f["q0.9"] = -2., -1., np.where(steps == 96, -.5, 0.)
    if failed:
        metrics.loc[:2, list(n.METRICS)] = np.nan
        f.loc[:95, ["q0.1", "q0.5", "q0.9"]] = np.nan
    counts = dict(candidates=len(losses), valid=len(losses), evaluated=len(losses), undefined_scale=0,
                  contexts={"28d": dict(failed=int(failed), fallback=0, crossed_steps=3)})
    return Cell(name, metrics, f, counts, {})


# Only ordinary stations versus sun belongs to this family.
def test_n_f6s_uses_solar_control() -> None:
    plan = n.plan("october", "solar")
    assert set(zip(plan.sensor, plan.context)) == {(s, f"{d}d") for s in tasks.set_stations("october")
                                                   for d in (1, 28)}
    assert plan.model.eq("chronos2+stations").all() and plan.against.eq("chronos2+sun").all()
    assert plan.family.eq("F6-S").all() and plan.horizon_steps.eq(96).all()


# Distinguish visible history in formal identities even though both records have context 28.
def test_n_f6n_uses_visible_days() -> None:
    plan = n.plan("external", "padded")
    assert len(plan) == 6 and plan.family.eq("F6-N").all()
    for day in (1, 7):
        rows = plan[plan.context == f"{day}d"]
        assert set(rows.sensor) == set(tasks.set_stations("external"))
        assert rows.against_context.eq(f"{day}d").all()
        assert rows.model.eq(f"chronos2_new{day}+stations").all()
        assert rows.against.eq(f"chronos2_new{day}+sun").all()


# Hand Holm factors with opposing order at the two bandwidths. A foreign key must never be pooled.
def test_n_corrections_are_separate() -> None:
    plan = n.plan("october", "solar")
    rows = plan.assign(pvalue=[.001, .009, .02, .2, .4, .9], pvalue_28=[.9, .4, .2, .02, .009, .001],
                       n_origins=60, note="", mean_loss_difference=-1.)
    table = n.correct(plan, rows)
    np.testing.assert_allclose(table.pvalue_holm, [.006, .045, .08, .6, .8, .9])
    np.testing.assert_allclose(table.pvalue_holm_28, [.9, .8, .6, .08, .045, .006])
    assert not table.robust_superiority.any()
    for key in ("population", "family", "period", "snapshot_id"):
        with pytest.raises(ValueError):
            n.correct(plan, rows.assign(**{key: "foreign"}))
    with pytest.raises(ValueError):
        n.correct(plan, pd.concat([rows, rows]))


# One real p=.009 would pass in five slots. It must fail in six, even when all other rows are absent.
def test_n_missing_position_retains_family_size() -> None:
    plan = n.plan("external", "solar")
    rows = plan.iloc[:1].assign(pvalue=.009, pvalue_28=.001, n_origins=60, note="", mean_loss_difference=-1.)
    table = n.correct(plan, rows)
    assert len(table) == 6 and table.available.sum() == 1
    assert table.pvalue_holm.iloc[0] == pytest.approx(.054)
    assert table.pvalue_holm_28.iloc[0] == pytest.approx(.006)
    assert not table.significant_holm.any() and not table.robust_superiority.any()
    assert table.pvalue_holm.iloc[1:].isna().all()
    assert not n.correct(plan, rows.iloc[:0]).available.any()
    partial = n.correct(plan, rows.assign(pvalue=.001, pvalue_28=np.nan))
    assert not partial.available.any() and not partial.significant_holm.any()


# Recompute the Bartlett HAC variance, Harvey factor and Student tails without the report machinery.
def test_n_signed_gain_and_interval() -> None:
    diff = np.sin(np.arange(60) / 3) / 10 - .03
    a, b = cell("a", 1 + diff), cell("b", np.ones(60))
    row, ledger = n.compare(a, b, formal=True)
    assert row["gain"] == pytest.approx(-diff.mean()) and row["MASE_difference"] == pytest.approx(diff.mean())
    assert len(ledger) == 60 and ledger[0]["a_line"] == 4
    x = diff - diff.mean()
    for suffix, lag in (("", 4), ("_28", 28)):
        var = x @ x + 2 * sum((1 - j / (lag + 1)) * (x[j:] @ x[:-j]) for j in range(1, lag + 1))
        stat = diff.sum() / np.sqrt(var) * np.sqrt((60 + 1 - 8 + 12 / 60) / 60)
        assert row["lags" + suffix] == lag
        assert row["pvalue" + suffix] == pytest.approx(2 * t.cdf(-abs(stat), 59))
    # Local time starts at 20:00. Day 3 has no issues.
    days = (np.arange(64) * 6 + 20) // 24
    days = np.delete(days, slice(9, 13))
    starts = np.random.default_rng(0).integers(0, 17, (2000, 3))
    draws = (starts[:, :, None] + np.arange(7)).reshape(2000, -1)[:, :17] % 17
    means = [np.average(diff, weights=np.bincount(draw, minlength=17)[days]) for draw in draws]
    np.testing.assert_allclose([row["low_block7"], row["high_block7"]], np.quantile(means, [.025, .975]))


# Count misses and preserve partial coverage counts without publishing a successful subset.
def test_n_coverage_uses_complete_raw_steps() -> None:
    a, b = cell("a", np.ones(8)), cell("b", np.ones(8), failed=True)
    row, ledger = n.compare(a, b, formal=True)
    assert row["a_hits"] == 760 and row["a_steps"] == 768 and row["a_COV80"] == 95 / 96
    assert row["b_steps"] == 672 and row["b_failed"] == 1 and np.isnan(row["b_COV80"])
    assert row["n_origins"] == 8 and ledger[0]["b_status"] == "failed"
    assert np.isnan(row["pvalue"]) and np.isnan(row["gain"])


# Exercise both inclusive margins without rounding into a pass.
def test_n_gate_p_inclusive_bounds() -> None:
    for sign in (-1, 1):
        assert n.gate_cell(sign * .02, sign * .03, 1, 0) == "pass"
        assert n.gate_cell(sign * np.nextafter(.02, 1), 0., 1, 0) == "fail"
        assert n.gate_cell(0., sign * np.nextafter(.03, 1), 1, 0) == "fail"
    assert n.gate_cell(0., np.nan, 1, 0) == "incomplete"
    assert n.gate_cell(0., 0., 0, 0) == "incomplete"
    assert n.gate_cell(0., 0., 1, 1) == "incomplete"


# An entire missing station or one duplicated key cannot produce a complete gate.
def test_n_gate_p_requires_every_cell() -> None:
    rows = [{"sensor": s, "days": day, "verdict": "pass"} for net in ("october", "external")
            for s in tasks.set_stations(net) for day in runner.SHORT_TARGET_DAYS]
    assert n.gate_verdict(rows) == "pass"
    assert n.gate_verdict(rows[:-1]) == "incomplete"
    assert n.gate_verdict(rows[:24]) == "incomplete"
    with pytest.raises(ValueError):
        n.gate_verdict(rows + rows[:1])
    rows[-1]["verdict"] = "incomplete"
    assert n.gate_verdict(rows) == "incomplete"
    rows[-1]["verdict"] = "fail"
    assert n.gate_verdict(rows) == "fail"


# Check the actual comparison roster, including controls retained after a gate failure.
def test_n_gate_p_blocks_long_short() -> None:
    for outcome in ("pass", "fail", "incomplete"):
        roster = list(n.contrasts("october", "padded", outcome))
        long = [r for r in roster if r["against"] == "chronos2+stations"]
        assert len(long) == (24 if outcome == "pass" else 0)
        assert sum(r["against"].endswith("+sun") for r in roster) == 24
        assert sum(r["family"] == "F6-N" for r in roster) == 6


# Hold both references fixed on the intersection. One missing origin would reverse the winner on a wider grid.
def test_n_map_preserves_references() -> None:
    cells = {}
    stations = tasks.set_stations("external")
    for j, station in enumerate(stations):
        cells[station, "ag_naive", 28] = cell("last", np.array([0., 2., 2., 2.]))
        cells[station, "ag_snaive96", 28] = cell("daily", np.array([100., 2., 2., 2.]))
        for day in runner.SHORT_TARGET_DAYS:
            for suffix in ("", "+sun", "+stations"):
                name = f"chronos2_new{day}{suffix}"
                item = cell(name, np.full(4, float(2 ** j)))
                if day == 14 and not suffix:
                    item.metrics = item.metrics.iloc[3:]
                    item.forecasts = item.forecasts.iloc[96:]
                    item.counts.update(valid=3, evaluated=3)
                cells[station, name, day] = item
    table = n.padded_map("external", cells)
    assert len(table) == 216 and table.n_origins.eq(3).all()
    assert table.better.eq("ag_snaive96").all() and table.simple_tie.all()
    np.testing.assert_allclose(table.skill_better, 0., atol=1e-14)
    assert table[table.horizon_steps == 96].hits.eq(285).all()
    assert table[table.horizon_steps == 24].steps.eq(72).all()
    del cells[stations[0], "ag_naive", 28]
    incomplete = n.padded_map("external", cells)
    assert incomplete[incomplete.sensor == stations[0]].n_origins.eq(0).all()
    assert incomplete.skill_better.isna().all()


# Conflicting flags must stop before any stored run is opened, including implicit legacy dispatch.
def test_n_modes_preserve_legacy_reports(monkeypatch: pytest.MonkeyPatch) -> None:
    base = ["make_report", "--runs", "missing", "--out", "missing", "--snapshot", "snapshot", "--task-set", "october"]
    for args in (["--common-origins"], ["--fx"], ["--as", "x", "dir"], ["--picks", "x", "file", "dir"],
                 ["--test", "F6", "a@1d", "b@1d"], ["--padded-lock", "file"]):
        monkeypatch.setattr(sys, "argv", base + ["--neighbours", "solar", "--bundle", "x"] + args)
        with pytest.raises(SystemExit) as exc:
            make_report.main()
        assert exc.value.code == 2
    for extra in (["--bundle", "x"], ["--neighbours", "padded"], ["--neighbours", "solar"]):
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(SystemExit):
            make_report.main()


# Exercise both CLI builds with the same synthetic evidence in opposite input order.
def test_n_report_is_order_independent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    from benchmark import neighbour_inputs as ni
    from benchmark.models import CHRONOS2
    from benchmark.snapshot import sha256_file, write_raw_csv

    roster = {s: tasks.SensorTask("temperature", "AVG", "regular", "2026-09-21", "2026-10-01")
              for s in tasks.set_stations("october")}
    monkeypatch.setattr(tasks, "TASKS", roster)
    snapshot = tmp_path / "snapshot"
    times = pd.date_range("2026-08-01", "2026-10-01", freq="15min", inclusive="left")
    raw = pd.DataFrame({"created_at": times, "temperature": np.arange(len(times))})
    sensors = {}
    for s in roster:
        file = f"raw/{s}.csv.gz"
        sensors[s] = {"file": file, "sha256": write_raw_csv(raw, snapshot / file)}
    manifest = snapshot / "manifest.json"
    manifest.write_text(json.dumps({"snapshot_id": "sensbee-2026-10-01", "sensors": sensors}))
    monkeypatch.setitem(ni.SNAPSHOTS, "october", ("sensbee-2026-10-01", sha256_file(manifest)))
    code = dict(repo="sensbee_nvp", dirty=False, commit="a" * 40)
    monkeypatch.setattr(runner, "git_state", lambda: code)
    params = dict(model_id=CHRONOS2[0], revision=CHRONOS2[1], point_only=False, cross_learning=False,
                  library="chronos-forecasting", dtype="float32", device="cpu", context_length=8192,
                  batch_size=256, torch_threads=5)
    folders = []

    # Vary the origin error so DM has nonzero variance.
    def forecast(batch: list, horizon: int, levels: tuple, seed: int, covariates: list) -> tuple:
        q, status = runner.naive_forecaster(batch, horizon, levels, seed)
        if len(covariates[0].columns) > 3:
            q += (np.arange(len(batch)) % 5)[:, None, None]
        return q, status

    for cov in ("sun", "stations"):
        folder = runner.run(forecast, "chronos2+" + cov, snapshot, tmp_path, tasks=roster, context_days=(1, 28),
                            model_params=params, model_info={"chronos-forecasting": "2.3.2"}, covariates=cov)
        folders.append(str(folder))
        files = {f.name: sha256_file(f) for f in folder.iterdir()}
        digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        monkeypatch.setitem(ni.HISTORICAL, folder.name, digest)
    bundle = tmp_path / "bundle.csv"
    pd.DataFrame([dict(population="SensBee", contrast=f"FX{index}", family="F6", family_size=6,
                       sensor=s, context=day, bandwidth="robust", strength="favorable",
                       n_origins=37, A_steps=3552, B_steps=3552, A_COV80=.5, B_COV80=.75)
                  for s in roster for index, day in [(12, "1d"), (13, "28d")]]).to_csv(bundle, index=False)
    monkeypatch.setattr(n, "BUNDLE_SHA256", sha256_file(bundle))
    out = tmp_path / "reports"
    for order in (folders, folders[::-1]):
        monkeypatch.setattr(sys, "argv", ["make_report", "--runs", *order, "--out", str(out), "--neighbours",
                                          "solar", "--snapshot", str(snapshot), "--task-set", "october",
                                          "--bundle", str(bundle)])
        make_report.main()
    a, b = sorted(out.iterdir())
    assert {f.name: f.read_bytes() for f in a.iterdir()} == {f.name: f.read_bytes() for f in b.iterdir()}
    ledger = pd.read_csv(a / "pairing.csv")
    assert len(ledger[ledger.horizon_steps == 96]) == 6 * 37
    assert ledger.groupby("horizon_steps").size().to_dict() == {4: 222, 24: 222, 96: 222}
    comparisons = pd.read_csv(a / "comparisons.csv")
    assert comparisons.groupby("horizon_steps").size().to_dict() == {4: 6, 24: 6, 96: 6}
    assert comparisons.a_steps.eq(comparisons.horizon_steps * 37).all()
    assert comparisons.loc[comparisons.horizon_steps != 96, ["family", "pvalue", "pvalue_QL"]].isna().all().all()
    assert comparisons.loc[comparisons.horizon_steps != 96, "equivalent"].isna().all()
    family = pd.read_csv(a / "families.csv")
    assert len(family) == 6 and family.horizon_steps.eq(96).all() and family.pvalue_QL.notna().all()
    assert len(pd.read_csv(a / "bundle.csv")) == 6
    assert not (a / "gate_p.csv").exists() and not (a / "map.csv").exists()
    assert pd.read_csv(a / "families.csv").available.all()
    meta = json.loads((a / "report.json").read_text())
    assert len(meta["sources"]) == 2
    assert all(sha256_file(a / file) == digest for file, digest in meta["outputs"].items())


# Exercise the complete cross-network reporting path with one unavailable padded contrast and one failed gate arm.
def test_n_padded_build_retains_losses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = {}
    folders = []
    inventory = {"commit": "a" * 40, "runs": {}}
    for net in ("october", "external"):
        cells, sources = {}, {}
        data[net] = cells, sources
        for station in tasks.set_stations(net):
            for day in runner.SHORT_TARGET_DAYS:
                for model in ("chronos2", "chronos2+stations", f"chronos2_new{day}", f"chronos2_new{day}+sun",
                              f"chronos2_new{day}+stations"):
                    if net == "external" and model == "chronos2_new7+sun":
                        continue
                    run = net + "_" + model
                    if run not in sources:
                        folder = tmp_path / run
                        folder.mkdir()
                        folders.append(folder)
                        sources[run] = {"task_set": net, "model": model}
                        (folder / "run.json").write_text(json.dumps(sources[run]))
                        if "_new" in model:
                            inventory["runs"][run] = {}
                    failed = station == tasks.set_stations("october")[0] and model == "chronos2_new4"
                    cells[station, model, day] = cell(run, np.ones(8), failed)
            for ref in ("ag_naive", "ag_snaive96"):
                cells[station, ref, 28] = cell(ref, np.ones(8))
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps(inventory))
    monkeypatch.setattr(n, "load_inputs", lambda paths, snap, net, locks: data[net])
    report = n.build(folders, tmp_path, tmp_path, "october", "padded", peer_snapshot=tmp_path, padded_lock=lock)
    gates = pd.read_csv(report / "gate_p.csv")
    assert len(gates) == 48 and gates.overall.eq("incomplete").all()
    assert gates.verdict.eq("incomplete").sum() == 1
    assert len(pd.read_csv(report / "families.csv")) == 12
    assert len(pd.read_csv(report / "map.csv")) == 432
    comparisons = pd.read_csv(report / "comparisons.csv")
    assert len(comparisons[comparisons.horizon_steps == 96]) == 48
    assert comparisons.groupby("horizon_steps").size().to_dict() == {4: 48, 24: 48, 96: 48}
    assert comparisons.against.str.endswith("+sun").all()
    assert "equivalent" not in gates and gates.horizon_steps.eq(96).all()
    missing = comparisons[comparisons.note == "missing source"]
    assert missing.groupby("horizon_steps").size().to_dict() == {4: 3, 24: 3, 96: 3}
    assert missing.a_lost.eq(8).all() and missing.a_eligible.eq(8).all()
    ledger = pd.read_csv(report / "pairing.csv")
    assert ledger[ledger.b_status == "missing source"].groupby("horizon_steps").size().to_dict() == {
        4: 24, 24: 24, 96: 24}
    assert ledger.a_status.eq("failed").sum() == 1
    assert ledger.loc[ledger.a_status == "failed", "a_MAE"].isna().all()

    # Complete the synthetic grid. The extra rows are descriptive at all three windows.
    model = "chronos2_new7+sun"
    run = "external_" + model
    folder = tmp_path / run
    folder.mkdir()
    folders.append(folder)
    data["external"][1][run] = {"task_set": "external", "model": model}
    (folder / "run.json").write_text(json.dumps(data["external"][1][run]))
    inventory["runs"][run] = {}
    complete_lock = tmp_path / "complete.json"
    complete_lock.write_text(json.dumps(inventory))
    for station in tasks.set_stations("external"):
        data["external"][0][station, model, 7] = cell(run, np.ones(8))
    data["october"][0][tasks.set_stations("october")[0], "chronos2_new4", 4] = cell("october_chronos2_new4", np.ones(8))
    complete = n.build(folders, tmp_path, tmp_path, "october", "padded", peer_snapshot=tmp_path,
                       padded_lock=complete_lock)
    assert pd.read_csv(complete / "gate_p.csv").overall.eq("pass").all()
    pairs = pd.read_csv(complete / "comparisons.csv")
    extra = pairs[pairs.against == "chronos2+stations"]
    assert extra.groupby("horizon_steps").size().to_dict() == {4: 48, 24: 48, 96: 48}
    assert extra[["family", "pvalue", "pvalue_QL"]].isna().all().all()
    assert pairs.loc[pairs.family.isna(), "equivalent"].isna().all()
    assert pairs.loc[pairs.family == "F6-N", "equivalent"].eq(True).all()
    assert len(pd.read_csv(complete / "families.csv")) == 12
    for name in ("gate_p.csv", "map.csv", "families.csv", "comparisons.csv", "pairing.csv"):
        assert pd.read_csv(complete / name, nrows=0).columns.equals(pd.read_csv(report / name, nrows=0).columns)


# Each prefix must use its own scores, raw steps and source lines on the same pairwise calendar.
def test_n_descriptive_prefixes() -> None:
    a, b = cell("a", np.ones(8)), cell("b", np.ones(8))
    b.metrics = b.metrics.iloc[3:]
    b.forecasts = b.forecasts.iloc[96:]
    b.counts.update(valid=7, evaluated=7)
    b.exclusions[a.origins[0]] = "short history"
    a.metrics["MASE"] = a.metrics.horizon_steps / 4
    a.forecasts.loc[a.forecasts.step == 4, "q0.9"] = -.5
    for h, line, misses in [(4, 5, 1), (24, 6, 1), (96, 7, 2)]:
        row, ledger = n.compare(a, b, horizon=h)
        assert row["n_origins"] == 7 and row["a_lost"] == 1
        assert row["a_steps"] == row["b_steps"] == 7 * h
        assert row["a_hits"] == (h - misses) * 7
        assert row["COV80_difference"] == pytest.approx(-1 / h)
        assert row["MASE_difference"] == row["low_block7"] == row["high_block7"] == h / 4 - 1
        assert ledger[1]["a_line"] == ledger[1]["b_line"] == line
        assert ledger[0]["b_status"] == "short history"
        assert "pvalue" not in row and "pvalue_QL" not in row
    with pytest.raises(ValueError):
        n.compare(a, b, formal=True, horizon=24)


# The same paired losses support a formal verdict but only numerical effects on descriptive rows.
@pytest.mark.parametrize("horizon", [4, 24, 96])
def test_n_descriptive_equivalence_withheld(horizon: int) -> None:
    a = cell("stations", np.linspace(.985, .995, 60))
    b = cell("sun", np.ones(60))
    row, ledger = n.compare(a, b, horizon=horizon)
    assert row["n_origins"] == len(ledger) == 60
    assert row["a_steps"] == row["b_steps"] == 60 * horizon
    assert row["COV80_difference"] == 0
    assert row["MASE_difference"] == pytest.approx(-.01) and row["gain"] == pytest.approx(.01)
    assert row["small"] and -.02 < row["low_block7"] < row["high_block7"] < .02
    assert -.02 < row["low_day"] < row["high_day"] < .02
    formal, _ = n.compare(a, b, formal=True)
    assert formal["equivalent"]
    assert row["equivalent"] is None


# Equal point losses can accompany poor coverage or an incomplete grid. Neither warrants a gate equivalence claim.
def test_n_gate_has_no_equivalence_verdict() -> None:
    sensor = tasks.set_stations("october")[0]
    padded = cell("padded", np.ones(8))
    padded.forecasts["q0.9"] = -.5
    cells = {(sensor, "chronos2_new1", 1): padded, (sensor, "chronos2", 1): cell("short", np.ones(8))}
    rows = n.gate_table({"october": cells}, [])
    first = next(r for r in rows if r["sensor"] == sensor and r["days"] == 1)
    assert first["verdict"] == "fail" and n.gate_verdict(rows) == "incomplete"
    assert first["low_block7"] == first["high_block7"] == first["MASE_difference"] == 0
    assert first["COV80_difference"] == -95 / 96
    assert all("equivalent" not in r and r["horizon_steps"] == 96 for r in rows)


# Give QL the opposite direction to MAE and compute its primary DM statistic independently.
def test_n_secondary_ql_preserves_mae() -> None:
    diff = np.cos(np.arange(60) / 4) / 10 + .05
    a, b = cell("a", 1 - diff), cell("b", np.ones(60))
    a.metrics["QL"] = (1 + diff).repeat(3)
    result, _ = n.compare(a, b, formal=True)
    x = diff - diff.mean()
    variance = x @ x + 2 * sum((1 - lag / 5) * (x[lag:] @ x[:-lag]) for lag in range(1, 5))
    stat = diff.sum() / np.sqrt(variance) * np.sqrt((60 + 1 - 8 + 12 / 60) / 60)
    assert result["statistic_QL"] == pytest.approx(stat)
    assert result["pvalue_QL"] == pytest.approx(2 * t.cdf(-abs(stat), 59))
    assert result["statistic"] == pytest.approx(-stat)
    a.metrics["QL"] = 1.
    missing, _ = n.compare(a, b, formal=True)
    assert np.isnan(missing["pvalue_QL"]) and np.isnan(missing["statistic_QL"])
    for key in ("pvalue", "pvalue_28", "statistic", "statistic_28"):
        assert missing[key] == result[key]
    failed, _ = n.compare(a, cell("failed", np.ones(60), failed=True), formal=True)
    assert np.isnan(failed["pvalue_QL"])


# Missing steps cannot be counted as nonnegative predictions in any map prefix.
def test_n_failed_map_shares() -> None:
    sensor = tasks.set_stations("external")[0]
    full, failed = cell("full", np.ones(8)), cell("failed", np.ones(8), failed=True)
    cells = {(sensor, model, 28): full for model in ("ag_naive", "ag_snaive96")}
    for d in runner.SHORT_TARGET_DAYS:
        for suffix in ("", "+sun", "+stations"):
            model = f"chronos2_new{d}{suffix}"
            cells[sensor, model, d] = failed if model == "chronos2_new4" else full
    table = n.padded_map("external", cells)
    bad = table[table.run_id == "failed"]
    assert len(bad) == 3 and bad.n_failed.eq(1).all()
    assert bad.steps.eq(7 * bad.horizon_steps).all()
    assert bad.negative_low.eq(bad.steps).all() and bad.negative_median.eq(bad.steps).all()
    for col in ("negative_q0.1", "negative_q0.5"):
        assert bad[col].isna().all()
        assert table.loc[table.run_id == "full", col].eq(1).all()


# Both networks can lack every map reference and every formal arm while one ordinary run remains.
def test_n_unavailable_output_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "ordinary"
    folder.mkdir()
    record = {"model": "chronos2", "task_set": "october"}
    (folder / "run.json").write_text(json.dumps(record))
    lock = tmp_path / "inventory.json"
    lock.write_text(json.dumps({"commit": "a" * 40, "runs": {}}))
    ordinary = {(tasks.set_stations("october")[0], "chronos2", 1): cell("ordinary", np.ones(8))}
    monkeypatch.setattr(n, "load_inputs", lambda paths, snap, net, locks:
                        (ordinary, {"ordinary": record}) if paths else ({}, {}))
    output = n.build([folder], tmp_path, tmp_path, "october", "padded", peer_snapshot=tmp_path, padded_lock=lock)
    grid = pd.read_csv(output / "map.csv")
    assert len(grid) == 432 and grid.note.eq("missing source").all()
    assert grid[[*n.METRICS, "ci_low", "ci_high", "n_failed", "n_fallback", "negative_q0.5"]].isna().all().all()
    family = pd.read_csv(output / "families.csv")
    assert len(family) == 12 and not family.available.any()
    assert family[["statistic", "lags", "statistic_28", "lags_28", "statistic_QL", "pvalue_QL",
                   "mean_loss_difference", "a_COV80", "b_COV80", "low_block7"]].isna().all().all()
    assert not family.significant_holm.any() and not family.significant_holm_28.any()
    assert "unavailable" in (output / "summary.md").read_text()


# Historical and incremental forecasts use separate denominators. Show the observed direction and any missing arm.
def test_n_summary_reports_coverage() -> None:
    bundle = pd.DataFrame([dict(sensor="station", family="FX", family_size=39, context="1d", strength="favorable",
                                bandwidth="robust", n_origins=10, A_COV80=.45, B_COV80=.7, A_steps=960, B_steps=960)])
    formal = dict(sensor="station", family="F6-S", context="1d", n_origins=8, robust_superiority=False,
                  bandwidth="unavailable", MASE_difference=.01, a_COV80=.5, b_COV80=.625, a_steps=768, b_steps=768)
    tables = {"bundle.csv": bundle, "families.csv": pd.DataFrame([formal])}
    summary = n._summary(tables, None)
    assert "fell" in summary and "70.0%" in summary and "45.0%" in summary and "10 pairs" in summary
    assert "50.0%" in summary and "62.5%" in summary and "8 pairs" in summary
    assert "960" in summary and "768" in summary
    history, incremental = [line for line in summary.splitlines() if line.startswith("- ")]
    assert "10 pairs" in history and "fell from 70.0% for plain Chronos-2 (960 steps) to 45.0% for stations" in history
    assert "8 pairs" in incremental and "fell from 62.5% for sun (768 steps) to 50.0% for stations" in incremental
    tables["families.csv"] = pd.DataFrame([dict(formal, family="F6-N", b_COV80=np.nan, b_steps=672)])
    padded = n._summary(tables, "incomplete")
    assert "50.0%" in padded and "672" in padded and "unavailable" in padded and "nan" not in padded.lower()
    assert "unavailable for padded sun (672 steps)" in padded and "50.0% for padded stations (768 steps)" in padded
    assert "padded plain minus same-length ordinary plain" in padded


# The primary margin decision uses the EWC interval. The former block interval keeps its own column.
def test_n_primary_equivalence_uses_the_ewc_interval() -> None:
    drift = np.linspace(-.05, .03, 60)
    a, b = cell("stations", 1 + drift), cell("sun", np.ones(60))
    formal, _ = n.compare(a, b, formal=True)
    expected = n.inference.ewc(pd.Series(1 + drift, a.origins), pd.Series(np.ones(60), b.origins))
    assert (formal["low_ewc"], formal["high_ewc"]) == pytest.approx((expected["low"], expected["high"]))
    assert formal["low_ewc"] < -.02 < formal["MASE_difference"] and formal["equivalent_ewc"] is False
    tight, _ = n.compare(cell("stations", 1 + drift / 10), b, formal=True)
    assert tight["equivalent_ewc"] is True
    described, _ = n.compare(a, b)
    assert described["equivalent_ewc"] is None and described["low_ewc"] == formal["low_ewc"]
    short, _ = n.compare(cell("stations", 1 + drift[:20]), cell("sun", np.ones(20)), formal=True)
    assert short["equivalent_ewc"] is None and short["interval_note_ewc"] == "shorter than 14 days"
