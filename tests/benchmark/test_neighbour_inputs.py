# Synthetic runner artifacts for the October neighbour controls. No weights or external data.
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from benchmark import covariates, runner, tasks
from benchmark.models import CHRONOS2
from benchmark.snapshot import sha256_file, write_raw_csv

COMMIT = "a" * 40


# Give both neighbours a gap at the same instant, then change all of their future measurements.
def test_n_simultaneous_neighbour_gaps() -> None:
    origin = pd.Timestamp("2026-09-10")
    index = pd.date_range(origin - pd.Timedelta("29d"), periods=30 * 96, freq="15min")
    station, *others = tasks.set_stations("october")
    task = tasks.TASKS[station]
    frames = {s: pd.DataFrame({"created_at": index, "temperature": np.arange(len(index), dtype=float) + j})
              for j, s in enumerate([station, *others])}
    series = tasks.target_series(frames[station], task)
    windows = []
    for sentinel in (10000, -10000):
        for other in others:
            frames[other].loc[96:98, "temperature"] = np.nan
            frames[other].loc[frames[other].created_at >= origin, "temperature"] = sentinel
        frame, kinds, _ = covariates.build("stations", station, frames, series, task, origin,
                                          (index[0], index[-1]), (station, *others))
        window = covariates.covariate_window(frame, kinds, origin, index[96:-96])
        for j, other in enumerate(others, 1):
            values = window[f"temperature_{other}"]
            assert values.iloc[:3].eq(95 + j).all() and values.iloc[-96:].isna().all()
        assert set(window.attrs["future_columns"]) == {"tod_sin", "tod_cos", "solar_elevation"}
        windows.append(window)
    pd.testing.assert_frame_equal(*windows)


# Use actual runner serialization, statuses, covariate coverage and metric addresses.
@pytest.fixture
def artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    from benchmark import neighbour_inputs as ni

    snapshot = tmp_path / "snapshot"
    names = tasks.set_stations("october")
    roster = {s: tasks.SensorTask("temperature", "AVG", "regular", "2026-09-29", "2026-10-01") for s in names}
    monkeypatch.setattr(tasks, "TASKS", roster)
    times = pd.date_range("2026-08-01", "2026-10-01", freq="15min", inclusive="left")
    raw = pd.DataFrame({"created_at": times, "temperature": np.arange(len(times))})
    sensors = {}
    for s in names:
        file = f"raw/{s}.csv.gz"
        sensors[s] = {"file": file, "sha256": write_raw_csv(raw, snapshot / file)}
    manifest = snapshot / "manifest.json"
    manifest.write_text(json.dumps({"snapshot_id": "sensbee-2026-10-01", "until": "2026-10-01", "sensors": sensors}))
    monkeypatch.setitem(ni.SNAPSHOTS, "october", ("sensbee-2026-10-01", sha256_file(manifest)))
    params = dict(model_id=CHRONOS2[0], revision=CHRONOS2[1], point_only=False, cross_learning=False,
                  library="chronos-forecasting", dtype="float32", device="cpu", context_length=8192,
                  batch_size=256, torch_threads=5)

    # A missing forecast still has every step, a score row at each prefix and an eligible origin.
    def forecast(batch: list, horizon: int, levels: tuple, seed: int, covariates: list) -> tuple:
        q, status = runner.naive_forecaster(batch, horizon, levels, seed)
        q[1] = np.nan
        status[1:3] = ["failed", "fallback"]
        return q, status

    paths = []
    with patch.object(runner, "git_state", autospec=True, return_value=dict(repo="sensbee_nvp", dirty=False,
                                                                           commit=COMMIT)):
        for cov in ("sun", "stations"):
            model, masking = runner.short_target_recipe(2, (28,), roster, "october", cov)
            paths.append(runner.run(forecast, model, snapshot, tmp_path, tasks=roster, context_days=(28,),
                                    model_params=params | masking, model_info={"chronos-forecasting": "2.3.2"},
                                    target_days=2, covariates=cov))
    return snapshot, paths, names[0]


# Rebind the test-only inventory after deliberate corruption, so internal guards are exercised too.
def locks(paths: list[Path]) -> dict:
    hashes = {p.name: {f.name: sha256_file(f) for f in p.iterdir()} for p in paths}
    return {"commit": COMMIT, "runs": hashes}


# Authenticate all four files, then check model identity even with matching file hashes.
def test_n_source_identity(artifacts: tuple) -> None:
    from benchmark import neighbour_inputs as ni

    snapshot, paths, _ = artifacts
    saved = locks(paths)
    path = paths[0] / "run.json"
    record = json.loads(path.read_text())
    record["model_params"]["revision"] = "b" * 40
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="LOCK"):
        ni.load_inputs(paths, snapshot, "october", saved)
    with pytest.raises(ValueError, match="PIN"):
        ni.load_inputs(paths, snapshot, "october", locks(paths))
    with pytest.raises(ValueError, match="SNAPSHOT"):
        ni.load_inputs(paths, snapshot, "external", saved)
    manifest = snapshot / "manifest.json"
    manifest.write_text(manifest.read_text() + " ")
    with pytest.raises(ValueError, match="SNAPSHOT"):
        ni.load_inputs(paths, snapshot, "october", saved)


# A second physical run cannot silently replace an existing visible-day recipe.
def test_n_context_sources_are_disjoint(artifacts: tuple) -> None:
    from benchmark import neighbour_inputs as ni

    snapshot, paths, _ = artifacts
    with pytest.raises(ValueError, match="OVERLAPPING"):
        ni.load_inputs(paths + paths[:1], snapshot, "october", locks(paths))


# Matching file locks do not turn an after-fill mask into the approved replay.
def test_n_rejects_invalid_padded_recipe(artifacts: tuple) -> None:
    from benchmark import neighbour_inputs as ni

    snapshot, paths, _ = artifacts
    path = paths[0] / "run.json"
    original = json.loads(path.read_text())
    for change in ({"target_masking": "after_fill"}, {"target_days": 3}, {"threshold": .3}, {"batch_size": 1}):
        record = dict(original, model_params=original["model_params"] | change)
        path.write_text(json.dumps(record))
        with pytest.raises(ValueError, match="PADDED"):
            ni.load_inputs(paths, snapshot, "october", locks(paths))
    path.write_text(json.dumps(dict(original, task_set="external")))
    with pytest.raises(ValueError, match="TASK SET"):
        ni.load_inputs(paths, snapshot, "october", locks(paths))


# Check the actual origin ledger against the unfilled snapshot even when the file is rehashed.
def test_n_calendar_reconstructed(artifacts: tuple) -> None:
    from benchmark import neighbour_inputs as ni

    snapshot, paths, _ = artifacts
    file = paths[0] / "origins.csv"
    table = pd.read_csv(file)
    table.loc[0, "valid"] = False
    table.to_csv(file, index=False)
    with pytest.raises(ValueError, match="CALENDAR"):
        ni.load_inputs(paths, snapshot, "october", locks(paths))


# A longer validity requirement on another run cannot remove a pair from this comparison.
def test_n_pairing_uses_each_eligible_calendar(artifacts: tuple) -> None:
    from benchmark import neighbour_inputs as ni

    snapshot, paths, station = artifacts
    cells, _ = ni.load_inputs(paths, snapshot, "october", locks(paths))
    a, b = [cells[station, f"chronos2_new2+{cov}", 2] for cov in ("sun", "stations")]
    different = ni.Cell("third", a.metrics.iloc[3:], a.forecasts.iloc[96:], a.counts, a.exclusions)
    assert list(ni.paired([a, b])) == list(a.origins)
    assert list(ni.paired([a, different])) == list(a.origins[1:])


# A full source retains the failed row and its original physical line through sorting and pairing.
def test_n_pairing_preserves_failed_origins(artifacts: tuple) -> None:
    from benchmark import neighbour_inputs as ni

    snapshot, paths, station = artifacts
    cells, _ = ni.load_inputs(paths, snapshot, "october", locks(paths))
    a, b = [cells[station, f"chronos2_new2+{cov}", 2] for cov in ("sun", "stations")]
    rows = a.prefix(96, ni.paired([a, b]))
    assert rows.status.tolist() == ["ok", "failed", "fallback", "ok", "ok"]
    assert rows.metric_line.tolist() == [4, 7, 10, 13, 16]
    assert np.isnan(rows.MAE.iloc[1]) and rows.scale.eq(96).all()
