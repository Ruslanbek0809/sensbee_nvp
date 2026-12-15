# The padded weather experiment hides the target before filling, independently of eligibility, scale and neighbours.

import json
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from benchmark import runner
from benchmark.models import chronos_models
from benchmark.snapshot import MANIFEST_NAME, write_raw_csv
from benchmark.tasks import HORIZON, QUANTILE_LEVELS, SensorTask, set_stations
from scripts import run_harness as cli


# Check the adapter independently of the runner, including unmasked originals and missing visible values.
def test_wrapper_masks_only_copies_and_preserves_covariates(make_contexts):
    contexts = make_contexts(2, 28)
    contexts[0].iloc[-192] = np.nan
    originals = [c.copy() for c in contexts]
    windows = [pd.DataFrame({"p": range(29 * 96)}, index=pd.date_range(c.index[0], periods=29 * 96, freq="15min"))
               for c in contexts]
    saved = [w.copy() for w in windows]

    # Sum all visible inputs so a leaked prefix changes the result.
    def forecast(batch, horizon, levels, seed, covariates=None):
        assert covariates is windows and seed == 7
        for c, original in zip(batch, originals):
            assert c.index.equals(original.index) and c.iloc[:-192].isna().all()
            pd.testing.assert_series_equal(c.iloc[-192:], original.iloc[-192:])
        return np.stack([np.full((horizon, len(levels)), c.sum()) for c in batch]), ["ok"] * len(batch)

    wrapped = chronos_models.short_target_forecaster(forecast, 2)
    result, status = wrapped(contexts, HORIZON, QUANTILE_LEVELS, 7, covariates=windows)
    assert status == ["ok", "ok"]
    for i, original in enumerate(originals):
        pd.testing.assert_series_equal(contexts[i], original)
        pd.testing.assert_frame_equal(windows[i], saved[i])
        np.testing.assert_allclose(result[i], original.iloc[-192:].sum())


# A 28-day ramp plus one future day. Perturbing the last hidden value between its two daily neighbours
# leaves the sum of daily absolute differences unchanged. The gaps are at and inside the visible boundary.
def test_hidden_value_cannot_fill_across_boundary_in_harness(tmp_path, monkeypatch):
    station, *others = set_stations("october")
    task = SensorTask("temperature", "AVG", "regular", "2026-01-29", "2026-01-30")
    monkeypatch.setitem(cli.ZERO_SHOT, "chronos2", replace(cli.ZERO_SHOT["chronos2"], build=lambda: (forecast, {})))
    monkeypatch.setitem(cli.task_set("october", tmp_path)[0], station, task)
    index = pd.date_range("2026-01-01", periods=29 * 96, freq="15min")
    ramp = np.arange(len(index), dtype=float)
    seen, forecasts, eligibility = [], [], []

    # Any leak, including a single value at the boundary, contributes to the forecast.
    def forecast(batch, horizon, levels, seed, covariates=None):
        seen.append((batch[0], covariates[0]))
        return np.full((1, horizon, len(levels)), batch[0].sum()), ["ok"]

    for delta in (-50, 50):
        directory = tmp_path / str(delta)
        values = ramp.copy()
        values[:96] += 96  # first daily difference is zero for each of the 96 slots
        values[-289] += delta
        values[[-288, -280]] = np.nan
        sensors = {}
        for name in (station, *others):
            raw = pd.DataFrame({"created_at": index, "temperature": values if name == station else ramp})
            file = f"raw/{name}.csv.gz"
            sensors[name] = {"file": file, "sha256": write_raw_csv(raw.dropna(), directory / file)}
        (directory / MANIFEST_NAME).write_text(json.dumps({"snapshot_id": "test", "sensors": sensors}))
        monkeypatch.setattr(sys, "argv", ["run_harness", "--snapshot", str(directory), "--out", str(directory),
                                          "--model", "chronos2", "--contexts", "28", "--target-days", "2",
                                          "--sensors", station, "--covariates", "stations"])
        cli.main()
        run_dir, = directory.glob("*_chronos2_new2+stations")
        metrics = pd.read_csv(run_dir / "metrics.csv")
        # Both gaps remove two daily differences. The 96 zero differences are outside the visible history.
        np.testing.assert_allclose(metrics["scale"], 96 * (26 * 96 - 4) / (27 * 96 - 4))
        assert metrics["context_steps"].eq(28 * 96).all()
        eligibility.append(pd.read_csv(run_dir / "origins.csv"))
        forecasts.append(pd.read_csv(run_dir / "forecasts.csv.gz"))
        context, window = seen[-1]
        assert context.index.equals(index[:-96]) and context.iloc[:-191].isna().all()
        assert context.iloc[-184] == ramp[-281] and context.iloc[-1] == ramp[-97]
        assert window.index.equals(index)
        assert window[f"temperature_{others[0]}"].iloc[:28 * 96].equals(pd.Series(ramp[:-96], index=index[:-96]))
        assert window[f"temperature_{others[0]}"].iloc[-96:].isna().all()
    pd.testing.assert_series_equal(seen[0][0], seen[1][0])
    pd.testing.assert_frame_equal(*forecasts)
    pd.testing.assert_frame_equal(*eligibility)
    assert eligibility[0]["valid"].tolist() == [True]


SHORT_PARAMS = {"target_days": 2, "base_model": "chronos2", "target_masking": "mask_before_ffill_keep_grid"}


# Direct calls must reject inconsistent identities before reading data or writing a run.
@pytest.mark.parametrize("changes", [
    {"model": "chronos2", "model_params": {}},
    {"model": "chronos2_new3"},
    {"model_params": {}},
    {"model_params": {**SHORT_PARAMS, "target_masking": "after_fill"}},
    {"model_params": {**SHORT_PARAMS, "base_model": "tirex"}},
    {"model_params": {**SHORT_PARAMS, "target_days": 1}},
    {"model_params": {**SHORT_PARAMS, "band_factor": 1.2}},
    {"model_params": {**SHORT_PARAMS, "threshold": 0.3}},
    {"target_days": None, "model_params": {}},
    {"target_days": None, "model": "chronos2"},
    {"target_days": 6, "model": "chronos2_new6", "model_params": {**SHORT_PARAMS, "target_days": 6}},
    {"model": "chronos2_new2+stations96", "covariates": "stations96"},
    {"covariates": "sun"},
    {"task_set": "external"},
    {"tasks": {}},
    {"tasks": {"EISHALLE": runner.TASKS["EISHALLE"]}},
    {"context_days": (14,)},
])
def test_direct_runner_rejects_inconsistent_short_target(tmp_path, changes):
    station = set_stations("october")[0]
    options = dict(model="chronos2_new2", tasks={station: runner.TASKS[station]}, context_days=(28,),
                   target_days=2, model_params=SHORT_PARAMS)
    with pytest.raises(ValueError, match="SHORT TARGET"):
        runner.run(lambda *_: pytest.fail("unexpected forecast"), snapshot_dir=tmp_path, out_root=tmp_path,
                   **(options | changes))
    assert not list(tmp_path.iterdir())
