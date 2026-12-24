# Tests for benchmark/runner.py on a tiny synthetic snapshot written to tmp_path (no network):
# - the files and the provenance of a run
# - the check forecasters
# - determinism by seed, and no overwriting
# - failed origins, fallbacks and crossed quantiles are counted instead of dropped or hidden
# - the trainer hook of fitted models (once per sensor, only data before the period, a failed fit fails the sensor)
# - the origin stride and a forecaster's diagnostics
# - pooled fits: one fit per sensor kind, cut at the kind's earliest period start, and their refusals
# - a January task set built from a snapshot: a hall is fitted up to its window start (6a.11, P1)

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmark.runner import CHECK_FORECASTERS, _predict, naive_forecaster, run
from benchmark.snapshot import MANIFEST_NAME, sha256_file, write_raw_csv
from benchmark.tasks import HORIZON, QUANTILE_LEVELS, SensorTask, task_set

QUANTILE_COLUMNS = [f"q{level:g}" for level in QUANTILE_LEVELS]


TIMES = pd.date_range("2026-01-01", "2026-02-10", freq="15min", inclusive="left")  # 40 days of 15-min rows


# Writes a snapshot with one weather-like sensor "W" (values at TIMES) and returns its folder and a task with a 4-day
# test period: 13 origins, every 6 h.
def _write_snapshot(tmp_path: Path, values: np.ndarray) -> tuple[Path, dict[str, SensorTask]]:
    snapshot_dir = tmp_path / "snapshot"
    sha256 = write_raw_csv(pd.DataFrame({"created_at": TIMES, "temperature": values}), snapshot_dir / "raw" / "W.csv.gz")
    manifest = {"snapshot_id": "test-snapshot", "sensors": {"W": {"file": "raw/W.csv.gz", "sha256": sha256}}}
    (snapshot_dir / MANIFEST_NAME).write_text(json.dumps(manifest))
    return snapshot_dir, {"W": SensorTask("temperature", "AVG", "regular", "2026-02-01", "2026-02-05")}


# Values at TIMES whose daily pattern repeats exactly.
PERIODIC = np.tile(np.round(10 + 5 * np.sin(np.arange(96) * 2 * np.pi / 96), 3), len(TIMES) // 96)


# A snapshot whose daily pattern repeats exactly.
def _snapshot(tmp_path: Path) -> tuple[Path, dict[str, SensorTask]]:
    return _write_snapshot(tmp_path, PERIODIC)


# Reads a run's run.json.
def _record(run_dir: Path) -> dict:
    return json.loads((run_dir / "run.json").read_text())


# Random sorted quantiles drawn from the seed: a stand-in for a stochastic model.
def _random_forecaster(contexts, horizon, levels, seed):
    rng = np.random.default_rng(seed)
    return np.sort(rng.normal(size=(len(contexts), horizon, len(levels))), axis=-1), ["ok"] * len(contexts)


# Naive forecasts that misbehave on the origin `bad` ("nan": one NaN quantile, "raise": an exception) and report a
# fallback on the origin 6 h later.
def _flaky_forecaster(bad: pd.Timestamp, mode: str):
    def forecast(contexts, horizon, levels, seed):
        quantiles, status = naive_forecaster(contexts, horizon, levels, seed)
        for i, context in enumerate(contexts):
            origin = context.index[-1] + pd.Timedelta("15min")
            if origin == bad and mode == "raise":
                raise RuntimeError("model crashed")
            if origin == bad:
                quantiles[i, 3, 2] = np.nan
            if origin == bad + pd.Timedelta("6h"):
                status[i] = "fallback"
        return quantiles, status
    return forecast


# Naive forecasts with the quantiles in descending order (every step crossed).
def _reversed_forecaster(contexts, horizon, levels, seed):
    quantiles, status = naive_forecaster(contexts, horizon, levels, seed)
    return quantiles + np.arange(len(levels))[::-1], status


def test_run_writes_raw_results_and_provenance(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    run_dir = run(naive_forecaster, "naive", snapshot_dir, tmp_path / "runs", tasks=tasks, context_days=(1, 7),
                  run_id="r1", model_params={"note": "check"})

    forecasts = pd.read_csv(run_dir / "forecasts.csv.gz")
    assert list(forecasts.columns) == ["sensor", "context", "origin", "step", "timestamp", "status", "y",
                                       *QUANTILE_COLUMNS]
    assert len(forecasts) == 13 * 2 * 96  # origins × contexts × steps
    assert len(pd.read_csv(run_dir / "metrics.csv")) == 13 * 2 * 3  # origins × contexts × horizons
    origins = pd.read_csv(run_dir / "origins.csv")
    assert len(origins) == 13 and origins["valid"].all()

    record = _record(run_dir)
    assert record["run_id"] == "r1" and record["model"] == "naive" and record["seed"] == 0
    assert record["model_params"] == {"note": "check"}
    assert record["snapshot"] == {"id": "test-snapshot",
                                  "manifest_sha256": sha256_file(snapshot_dir / MANIFEST_NAME)}
    assert record["forecasts_sha256"] == sha256_file(run_dir / "forecasts.csv.gz")
    assert record["counts"]["W"]["contexts"]["7d"] == {"ok": 13, "fallback": 0, "failed": 0, "crossed_steps": 0}
    assert record["counts"]["W"]["undefined_scale"] == 13  # an exactly periodic series has a zero seasonal scale
    assert record["settings"]["quantile_levels"] == list(QUANTILE_LEVELS)
    assert {"commit", "dirty"} <= set(record["code"]) and {"numpy", "pandas"} <= set(record["versions"])
    assert record["validity_context_days"] == [1, 7, 14, 28]  # the default rule, not stored in settings
    assert "validity_context_days" not in record["settings"]


# A run with a context longer than CONTEXT_DAYS checks that length too: 33 days need history from 2025-12-31 for the
# first origins, which the series doesn't have, so only the 5 origins from 2026-02-03 00:00 on stay valid.
def test_a_longer_run_context_is_part_of_the_validity_rule(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    record = _record(run(naive_forecaster, "naive", snapshot_dir, tmp_path / "runs", tasks=tasks, context_days=(1, 33)))

    assert record["validity_context_days"] == [1, 7, 14, 28, 33]
    assert record["counts"]["W"]["valid"] == 5
    assert record["counts"]["W"]["reasons"] == {"ok": 5, "short_history": 8}


def test_mase_and_sql_use_the_28_days_before_each_origin(tmp_path):
    # A ramp whose slope triples on 2026-01-20, inside every origin's 28-day window: each origin gets its own scale,
    # and a window shifted past the origin, or one shared scale, would give different values.
    values = np.cumsum(np.where(TIMES < pd.Timestamp("2026-01-20"), 0.01, 0.03))
    snapshot_dir, tasks = _write_snapshot(tmp_path, values)
    run_dir = run(naive_forecaster, "naive", snapshot_dir, tmp_path / "runs", tasks=tasks, context_days=(1, None))
    metrics = pd.read_csv(run_dir / "metrics.csv", parse_dates=["origin"])

    series = pd.Series(values, index=TIMES)
    scales = metrics.groupby("origin")["scale"].first()
    for origin, scale in scales.items():
        history = series.loc[origin - pd.Timedelta(days=28): origin - pd.Timedelta("15min")].to_numpy()
        assert scale == pytest.approx(np.mean(np.abs(history[96:] - history[:-96])))
    assert scales.nunique() == 13
    assert np.allclose(metrics["MASE"], metrics["MAE"] / metrics["scale"])
    assert np.allclose(metrics["SQL"], metrics["QL"] / metrics["scale"])

    steps = metrics.drop_duplicates(["context", "origin"]).set_index(["context", "origin"])["context_steps"]
    assert (steps.loc["1d"] == 96).all()
    assert all(n == (origin - TIMES[0]) // pd.Timedelta("15min") for origin, n in steps.loc["all"].items())


def test_check_forecasters_on_an_exactly_periodic_series(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    seasonal, _ = CHECK_FORECASTERS["seasonal_naive_96"]
    exact = pd.read_csv(run(seasonal, "seasonal_naive_96", snapshot_dir, tmp_path / "a", tasks=tasks,
                            context_days=(1,)) / "metrics.csv")
    assert (exact["MAE"] == 0).all() and (exact["QL"] == 0).all() and (exact["COV80"] == 1).all()

    naive = pd.read_csv(run(naive_forecaster, "naive", snapshot_dir, tmp_path / "b", tasks=tasks,
                            context_days=(1,)) / "metrics.csv")
    assert (naive["MAE"] > 0).all()
    assert np.allclose(naive["QL"], naive["MAE"])  # a point forecast used as every quantile: QL = MAE


def test_same_seed_gives_identical_bytes_and_another_seed_does_not(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    hashes = [_record(run(_random_forecaster, "random", snapshot_dir, tmp_path / folder, tasks=tasks,
                          context_days=(1,), seed=seed))["forecasts_sha256"]
              for folder, seed in (("a", 1), ("b", 1), ("c", 2))]
    assert hashes[0] == hashes[1] != hashes[2]


def test_an_existing_run_folder_is_refused(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    (tmp_path / "runs" / "r1").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        run(naive_forecaster, "naive", snapshot_dir, tmp_path / "runs", tasks=tasks, context_days=(1,), run_id="r1")


@pytest.mark.parametrize("mode", ["nan", "raise"])
def test_failed_and_fallback_origins_are_counted_not_dropped(tmp_path, mode):
    snapshot_dir, tasks = _snapshot(tmp_path)
    bad = pd.Timestamp("2026-02-02 06:00")
    run_dir = run(_flaky_forecaster(bad, mode), "flaky", snapshot_dir, tmp_path / "runs", tasks=tasks,
                  context_days=(1,))

    assert _record(run_dir)["counts"]["W"]["contexts"]["1d"] == {"ok": 11, "fallback": 1, "failed": 1,
                                                                 "crossed_steps": 0}
    forecasts = pd.read_csv(run_dir / "forecasts.csv.gz", parse_dates=["origin"])
    failed = forecasts[forecasts["origin"] == bad]
    assert len(failed) == 96 and (failed["status"] == "failed").all() and failed[QUANTILE_COLUMNS].isna().all().all()
    metrics = pd.read_csv(run_dir / "metrics.csv", parse_dates=["origin"])
    assert metrics.loc[metrics["origin"] == bad, "MAE"].isna().all()
    assert metrics.loc[metrics["origin"] != bad, "MAE"].notna().all()
    assert (metrics.loc[metrics["origin"] == bad + pd.Timedelta("6h"), "status"] == "fallback").all()


def test_crossed_quantiles_are_counted_then_sorted(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    run_dir = run(_reversed_forecaster, "reversed", snapshot_dir, tmp_path / "runs", tasks=tasks, context_days=(1,))

    assert _record(run_dir)["counts"]["W"]["contexts"]["1d"]["crossed_steps"] == 13 * 96
    quantiles = pd.read_csv(run_dir / "forecasts.csv.gz")[QUANTILE_COLUMNS].to_numpy()
    assert (np.diff(quantiles, axis=1) > 0).all()



# "All history" contexts differ in length per origin: the runner calls the forecaster once per length (in the original
# order), so an adapter never sees mixed lengths, and the result equals the forecaster on the whole mixed batch.
def test_contexts_of_different_lengths_are_forecast_one_length_per_call(make_contexts):
    contexts = [make_contexts(1, 2)[0], make_contexts(2, 1)[1], make_contexts(3, 2)[2], make_contexts(1, 7)[0]]
    calls = []

    def recording(batch, horizon, levels, seed):
        calls.append([len(c) for c in batch])
        return naive_forecaster(batch, horizon, levels, seed)

    quantiles, status = _predict(recording, contexts, QUANTILE_LEVELS, 0)
    whole, _ = naive_forecaster(contexts, HORIZON, QUANTILE_LEVELS, 0)

    assert calls == [[192, 192], [96], [672]] and status == ["ok"] * 4
    np.testing.assert_array_equal(quantiles, whole)


# A trainer that records what it was given and returns the naive forecaster; raises when fail is set.
def _recording_trainer(calls: list, fail: bool = False):
    def train(sensor, items, seed):
        calls.append((sensor, [item.copy() for item in items], seed))
        if fail:
            raise RuntimeError("fit diverged")
        return naive_forecaster, {"epochs": 3}
    return train


def test_a_trainer_is_fitted_once_per_sensor_on_data_before_the_period(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    calls = []
    trained = run(None, "trained", snapshot_dir, tmp_path / "a", tasks=tasks, context_days=(1, 7), seed=5,
                  trainer=_recording_trainer(calls))
    plain = run(naive_forecaster, "naive", snapshot_dir, tmp_path / "b", tasks=tasks, context_days=(1, 7))

    assert len(calls) == 1 and calls[0][0] == "W" and calls[0][2] == 5
    (item,) = calls[0][1]  # 31 gap-free days before the test start
    assert item.index[0] == TIMES[0] and item.index[-1] == pd.Timestamp("2026-01-31 23:45")
    record = _record(trained)
    fit = record["counts"]["W"]["fit"]
    assert fit["cutoff"].startswith("2026-02-01") and fit["items"] == 1 and fit["steps"] == 31 * 96
    assert fit["epochs"] == 3 and fit["fit_s"] >= 0
    assert record["trained"] is True and _record(plain)["trained"] is False
    assert record["forecasts_sha256"] == _record(plain)["forecasts_sha256"]  # the trained forecaster is used


def test_data_at_or_after_the_period_start_never_reaches_the_trainer(tmp_path):
    changed = np.where(TIMES >= pd.Timestamp("2026-02-01"), PERIODIC + 1000, PERIODIC)
    seen = []
    for name, data in (("a", PERIODIC), ("b", changed)):
        calls = []
        snapshot_dir, tasks = _write_snapshot(tmp_path / name, data)
        run(None, "trained", snapshot_dir, tmp_path / name / "runs", tasks=tasks, context_days=(1,),
            trainer=_recording_trainer(calls))
        seen.append(calls[0][1])
    assert len(seen[0]) == len(seen[1]) == 1
    pd.testing.assert_series_equal(seen[0][0], seen[1][0])


def test_a_failed_fit_fails_every_origin_of_that_sensor(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    run_dir = run(None, "trained", snapshot_dir, tmp_path / "runs", tasks=tasks, context_days=(1, 7),
                  trainer=_recording_trainer([], fail=True))

    counts = _record(run_dir)["counts"]["W"]
    assert counts["fit"]["error"] == "RuntimeError: fit diverged"
    assert counts["contexts"]["1d"] == counts["contexts"]["7d"] == {"ok": 0, "fallback": 0, "failed": 13,
                                                                     "crossed_steps": 0}
    forecasts = pd.read_csv(run_dir / "forecasts.csv.gz")
    assert len(forecasts) == 13 * 2 * 96 and forecasts[QUANTILE_COLUMNS].isna().all().all()


# The January set (6a.11, P1) built from a snapshot with two synthetic halls (conftest.py): Schwimmhalle reopened
# 2026-09-19, so its window and its training cutoff start 2026-10-17; Eishalle has not reopened and is left out.
def test_a_january_snapshot_fits_a_hall_up_to_its_window_start(tmp_path, hall_raw, hall_days):
    snapshot_dir = tmp_path / "snapshot"
    sensors = {}
    for name, hall in (("EISHALLE", "ice"), ("SCHWIMMHALLE", "swim")):
        sha256 = write_raw_csv(hall_raw(hall_days(hall)), snapshot_dir / "raw" / f"{name}.csv.gz")
        sensors[name] = {"file": f"raw/{name}.csv.gz", "sha256": sha256}
    (snapshot_dir / MANIFEST_NAME).write_text(json.dumps(
        {"snapshot_id": "test-january", "until": "2027-01-10T00:00:00", "sensors": sensors}))
    outages = tmp_path / "outages.json"
    outages.write_text(json.dumps({"snapshot_id": "test-january", "outages": []}))
    tasks, notes = task_set("january", snapshot_dir, outages)
    calls = []
    run_dir = run(None, "trained", snapshot_dir, tmp_path / "runs", tasks={"SCHWIMMHALLE": tasks["SCHWIMMHALLE"]},
                  context_days=(28,), trainer=_recording_trainer(calls), task_set="january", outages=outages)

    assert "EISHALLE" not in tasks and notes["EISHALLE"]["status"] == "not reopened"
    record = _record(run_dir)
    assert record["task_set"] == "january"
    assert record["counts"]["SCHWIMMHALLE"]["fit"]["cutoff"].startswith("2026-10-17")
    assert record["tasks"]["SCHWIMMHALLE"]["season_start"] == "2026-09-19"
    items = calls[0][1]
    assert [(str(i.index[0]), str(i.index[-1])) for i in items] == [
        ("2025-10-11 00:00:00", "2026-04-13 08:15:00"), ("2026-04-14 15:00:00", "2026-05-16 23:45:00"),
        ("2026-09-19 00:00:00", "2026-10-16 23:45:00")]
    origins = pd.read_csv(run_dir / "origins.csv", parse_dates=["origin"])
    assert origins["valid"].all()
    assert origins["origin"].min() == pd.Timestamp("2026-10-17") and origins["origin"].max() == pd.Timestamp(
        "2027-01-09")


def test_origin_stride_keeps_every_kth_valid_origin(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    run_dir = run(naive_forecaster, "naive", snapshot_dir, tmp_path / "runs", tasks=tasks, context_days=(1,),
                  origin_stride=4)

    record = _record(run_dir)
    assert record["origin_stride"] == 4 and "origin_stride" not in record["settings"]
    assert record["counts"]["W"]["valid"] == 13 and record["counts"]["W"]["evaluated"] == 4
    origins = pd.read_csv(run_dir / "forecasts.csv.gz", parse_dates=["origin"])["origin"].unique()
    # Origins 0, 4, 8 and 12 of the 6-h grid.
    assert list(origins) == list(pd.date_range("2026-02-01", periods=4, freq="24h"))


def test_run_needs_exactly_one_of_forecaster_and_trainer_and_a_positive_stride(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    with pytest.raises(ValueError, match="EITHER"):
        run(None, "x", snapshot_dir, tmp_path / "a", tasks=tasks)
    with pytest.raises(ValueError, match="EITHER"):
        run(naive_forecaster, "x", snapshot_dir, tmp_path / "b", tasks=tasks, trainer=_recording_trainer([]))
    with pytest.raises(ValueError, match="STRIDE"):
        run(naive_forecaster, "x", snapshot_dir, tmp_path / "c", tasks=tasks, origin_stride=0)


def test_fit_info_is_made_plain_json_or_fails_the_fit_at_once(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)

    def numpy_info(sensor, items, seed):
        return naive_forecaster, {"epochs": np.int64(7), "loss": np.float32(0.5)}

    def bad_info(sensor, items, seed):
        return naive_forecaster, {"model": object()}

    good = _record(run(None, "a", snapshot_dir, tmp_path / "a", tasks=tasks, context_days=(1,), trainer=numpy_info))
    assert good["counts"]["W"]["fit"]["epochs"] == 7 and good["counts"]["W"]["fit"]["loss"] == 0.5
    bad = _record(run(None, "b", snapshot_dir, tmp_path / "b", tasks=tasks, context_days=(1,), trainer=bad_info))
    assert "NOT JSON" in bad["counts"]["W"]["fit"]["error"]
    assert bad["counts"]["W"]["contexts"]["1d"]["failed"] == 13


# A forecaster's drain_diagnostics() is called once per sensor, after all its contexts, and its counts are recorded.
def test_forecaster_diagnostics_are_drained_into_the_sensor_counts(tmp_path):
    snapshot_dir, tasks = _snapshot(tmp_path)
    seen = {"origins": 0}

    def counting(contexts, horizon, levels, seed):
        seen["origins"] += len(contexts)
        return naive_forecaster(contexts, horizon, levels, seed)

    def drain():
        counts = {"origins": np.int64(seen["origins"])}
        seen["origins"] = 0
        return counts

    counting.drain_diagnostics = drain
    record = _record(run(counting, "x", snapshot_dir, tmp_path / "runs", tasks=tasks, context_days=(1, 2)))
    assert record["counts"]["W"]["diagnostics"] == {"origins": 26} and seen["origins"] == 0
    assert "diagnostics" not in _record(run(naive_forecaster, "y", snapshot_dir, tmp_path / "runs", tasks=tasks,
                                            context_days=(1,)))["counts"]["W"]


# Two weather-like sensors W1 (test from 2026-02-01) and W2 (test from 2026-02-03) with the PERIODIC values, plus a
# visitor sensor V when with_v is set.
def _pooled_snapshot(tmp_path: Path, with_v: bool = False) -> tuple[Path, dict[str, SensorTask]]:
    snapshot_dir = tmp_path / "snapshot"
    names = ["W1", "W2", "V"] if with_v else ["W1", "W2"]
    sensors = {}
    for name in names:
        column = "visitors_total" if name == "V" else "temperature"
        sha256 = write_raw_csv(pd.DataFrame({"created_at": TIMES, column: PERIODIC}),
                               snapshot_dir / "raw" / f"{name}.csv.gz")
        sensors[name] = {"file": f"raw/{name}.csv.gz", "sha256": sha256}
    (snapshot_dir / MANIFEST_NAME).write_text(json.dumps({"snapshot_id": "test-snapshot", "sensors": sensors}))
    tasks = {"W1": SensorTask("temperature", "AVG", "regular", "2026-02-01", "2026-02-05"),
             "W2": SensorTask("temperature", "AVG", "regular", "2026-02-03", "2026-02-07")}
    if with_v:
        tasks["V"] = SensorTask("visitors_total", "MAX", "visitors", "2026-02-01", "2026-02-05")
    return snapshot_dir, tasks


def test_a_pooled_fit_is_one_fit_per_kind_on_every_sensor_before_the_earliest_period_start(tmp_path):
    snapshot_dir, tasks = _pooled_snapshot(tmp_path)
    calls = []
    record = _record(run(None, "pooled", snapshot_dir, tmp_path / "runs", tasks=tasks, context_days=(1,),
                         trainer=_recording_trainer(calls), pooled=True))

    assert len(calls) == 1 and calls[0][0] == "regular (pooled)"
    items = calls[0][1]
    assert len(items) == 2  # one gap-free item per sensor, both cut at W1's earlier test start
    assert all(item.index[-1] == pd.Timestamp("2026-01-31 23:45") for item in items)
    fit = record["counts"]["W1"]["fit"]
    assert fit == record["counts"]["W2"]["fit"] and fit["pooled_sensors"] == ["W1", "W2"]
    assert fit["cutoff"].startswith("2026-02-01") and fit["items"] == 2
    assert record["pooled"] is True


def test_a_pooled_run_needs_a_trainer_no_covariates_and_two_sensors_per_kind(tmp_path):
    snapshot_dir, tasks = _pooled_snapshot(tmp_path, with_v=True)
    with pytest.raises(ValueError, match="POOLED RUN"):  # V is the only visitors sensor
        run(None, "x", snapshot_dir, tmp_path / "a", tasks=tasks, context_days=(1,), trainer=_recording_trainer([]),
            pooled=True)
    two = {name: tasks[name] for name in ("W1", "W2")}
    with pytest.raises(ValueError, match="POOLED RUN"):
        run(naive_forecaster, "x", snapshot_dir, tmp_path / "b", tasks=two, context_days=(1,), pooled=True)
    with pytest.raises(ValueError, match="POOLED RUN"):
        run(None, "x", snapshot_dir, tmp_path / "c", tasks=two, context_days=(1,), trainer=_recording_trainer([]),
            covariates="sun", pooled=True)


# Seasonal input reconstruction must use all authenticated peer columns, even for one context window.
def test_season_peers(tmp_path, monkeypatch):
    from benchmark import tasks, covariates as cv
    from benchmark.snapshot import load_snapshot

    names = tuple(tasks.EXTERNAL_TASKS)
    files = {}
    issue = pd.Timestamp("2026-02-01")
    for i, name in enumerate(names):
        raw = pd.DataFrame(dict(created_at=TIMES, temperature=PERIODIC+i))
        if i:
            raw = raw[raw.created_at > issue - pd.Timedelta(days=1)]
        digest = write_raw_csv(raw, tmp_path / f"{name}.csv.gz")
        files[name] = dict(file=f"{name}.csv.gz", sha256=digest)
    (tmp_path / MANIFEST_NAME).write_text(json.dumps(dict(snapshot_id="test", sensors=files)))
    monkeypatch.setitem(tasks.SEASON_NETWORKS, sha256_file(tmp_path / MANIFEST_NAME), "external")
    frames = load_snapshot(tmp_path)
    task = tasks.task_set("seasons", tmp_path)[0][names[0]]
    x = tasks.target_series(frames[names[0]], task)

    def inputs():
        frame, kinds, _ = cv.build("stations", names[0], frames, x, task, issue,
                                   (issue-pd.Timedelta(days=1), issue+pd.Timedelta(days=1)),
                                   tasks.set_stations("seasons", tmp_path))
        return cv.covariate_window(frame, kinds, issue, tasks.context_window(x, issue, 96).index)

    a = inputs()
    cols = [f"temperature_{s}" for s in names[1:]]
    assert a[cols].iloc[0].isna().all() and a[cols].iloc[96:].isna().all().all()
    peer = frames[names[1]]
    peer.loc[peer.created_at >= issue, "temperature"] += 50
    pd.testing.assert_frame_equal(a, inputs())
    peer.loc[peer.created_at < issue, "temperature"] += 5
    assert not a.equals(inputs())
    del frames[names[2]]
    with pytest.raises((KeyError, ValueError)):
        inputs()


# A broken batch must stop the seasonal job before a single-origin retry or a write.
@pytest.mark.parametrize("failure", ["exception", "shape", "statuses"])
def test_season_batch_failure(tmp_path, monkeypatch, failure):
    from benchmark import tasks

    path, roster = _snapshot(tmp_path)
    monkeypatch.setitem(tasks.SEASON_NETWORKS, sha256_file(path / MANIFEST_NAME), "october")
    monkeypatch.setattr(tasks, "seasonal_tasks", lambda network: roster)
    calls = []

    def broken(contexts, horizon, levels, seed):
        n = len(contexts)
        calls.append(n)
        if failure == "exception":
            raise RuntimeError("batch failed")
        return (np.zeros((n, horizon - int(failure == "shape"), len(levels))),
                ["ok"] * (n - int(failure == "statuses")))

    out = tmp_path / "runs"
    with pytest.raises((RuntimeError, ValueError), match="batch failed|MALFORMED BATCH"):
        run(broken, "ag_naive", path, out, tasks=roster, context_days=(28,), task_set="seasons")
    assert calls == [13] and not out.exists()
