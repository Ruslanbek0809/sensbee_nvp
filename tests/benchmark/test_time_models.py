# Offline cost checks. Only synthetic observations, clocks, files and callable doubles.
import csv
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import create_autospec, patch

import numpy as np
import pandas as pd
import pytest

from benchmark import covariates, models, tasks
from benchmark.snapshot import TIME_FORMAT, write_raw_csv
from scripts import time_models as tm

W = "MANEBACH_WEATHER_STATION"
H = "EISHALLE"
ORIGIN = pd.Timestamp("2026-08-06")
Q = np.broadcast_to(np.arange(9, dtype=float), (1, 96, 9)).copy()


# Include future values that would be visible to a window cut one bucket too late.
def series(origin: pd.Timestamp = ORIGIN, days: int = 30) -> pd.Series:
    index = pd.date_range(origin - pd.Timedelta(days=days), origin + pd.Timedelta(days=1), freq="15min")
    return pd.Series(np.where(index < origin, 3.0, 8000.0), index=index)


# All recipes contribute, and no forecast success field participates in the intersection.
def test_common_calendar_before_selection():
    all_times = pd.date_range(ORIGIN, periods=55, freq="6h")
    valid = {(m, s): all_times for m, s in tm.CELLS}
    valid["chronos2+sun", W] = all_times.delete(0)
    valid["ag_patchtst", W] = all_times.delete(1)
    valid["ag_savg672", H] = all_times.delete(3)
    panel = tm.common_panel(valid)
    assert list(panel[W]) == list(all_times[2:52])
    assert list(panel[H]) == list(all_times.delete(3)[:50])
    valid["ag_snaive96", W] = all_times[:51]
    with pytest.raises(ValueError, match="TOO FEW"):
        tm.common_panel(valid)


# Rebuild the recorded long validity grid from raw data. First issue fails only the 85-day check.
def test_original_context_validity(tmp_path):
    history = series(days=91)
    history.iloc[8 * 96:18 * 96] = np.nan
    task = tasks.TASKS[W]
    assert tasks.origin_table(history, task, "test", (28,)).iloc[0].valid
    table = tasks.origin_table(history, task, "test", (28, 85))
    assert table.iloc[0].reason == "low_coverage"
    table.assign(sensor=W).to_csv(tmp_path / "origins.csv", index=False, date_format=TIME_FORMAT)
    counts = dict(candidates=len(table), valid=int(table.valid.sum()), reasons=table.reason.value_counts().to_dict(),
                  contexts={name: dict(ok=0, failed=0, fallback=0, crossed_steps=0) for name in ("28d", "85d")})
    record = dict(context_days=[28, 85], counts={W: counts})
    valid = tm.calendar(tmp_path, record, {W: history})
    assert ORIGIN not in valid[W]
    table.loc[0, "valid"] = True
    table.assign(sensor=W).to_csv(tmp_path / "origins.csv", index=False, date_format=TIME_FORMAT)
    with pytest.raises(ValueError, match="CALENDAR"):
        tm.calendar(tmp_path, record, {W: history})


# Calendar serialization is sensor ordered, chronological, microsecond precision, LF terminated.
def test_panel_hash_and_chronology():
    morning = pd.Timestamp("2026-02-01")
    panel = {H: [morning], W: [ORIGIN, ORIGIN + pd.Timedelta(hours=6)]}
    payload = (b"MANEBACH_WEATHER_STATION,2026-08-06T00:00:00.000000\n"
               b"MANEBACH_WEATHER_STATION,2026-08-06T06:00:00.000000\n"
               b"EISHALLE,2026-02-01T00:00:00.000000\n")
    assert tm.panel_sha(panel) == hashlib.sha256(payload).hexdigest()
    valid = {(m, s): pd.date_range(ORIGIN, periods=50, freq="6h") for m, s in tm.CELLS}
    valid["ag_patchtst", W] = valid["ag_patchtst", W][::-1]
    with pytest.raises(ValueError, match="ORDER"):
        tm.common_panel(valid)


# The digest supplied by the caller is independent of files under examination.
def test_snapshot_and_source_identity(tmp_path):
    raw = tmp_path / "sample"
    raw.write_bytes(b"old")
    expected = tm.digest({"sample": hashlib.sha256(b"old").hexdigest()})
    assert tm.verify_files(tmp_path, ["sample"], expected)["sample"] == hashlib.sha256(b"old").hexdigest()
    raw.write_bytes(b"new")
    with pytest.raises(ValueError, match="SOURCE"):
        tm.verify_files(tmp_path, ["sample"], expected)

    # The manifest is pinned too. An edit that keeps the snapshot ID and the raw files is still refused.
    sha = write_raw_csv(pd.DataFrame({"created_at": [ORIGIN], "visitors_total": [4.]}), tmp_path / "raw.csv.gz")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"snapshot_id": "test", "sensors": {H: {"file": "raw.csv.gz", "sha256": sha}}}))
    pin = {"id": "test", "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    with patch.dict(tm.SNAPSHOT, pin):
        assert list(tm.snapshot(tmp_path)) == [H]
        manifest.write_text(manifest.read_text() + "\n")
        with pytest.raises(ValueError, match="SNAPSHOT HASH"):
            tm.snapshot(tmp_path)

    # A run whose files match their digests is refused when its record names another run or seed.
    hashes = {"forecasts.csv.gz": "f" * 64}
    record = dict(run_id=tm.ROSTER["ag_snaive96"], model="ag_snaive96", code={"dirty": False}, period="test",
                  snapshot=tm.SNAPSHOT, settings=tm.SETTINGS, seed=0, context_days=[28], model_params={},
                  forecasts_sha256=hashes["forecasts.csv.gz"], counts={s: {} for s in tasks.TASKS})
    with patch.object(tm, "verify_files", autospec=True, return_value=hashes), \
            patch.object(tm, "calendar", autospec=True, return_value={W: pd.DatetimeIndex([ORIGIN])}):
        for change in ({}, {"run_id": tm.ROSTER["ag_savg672"]}, {"seed": 1}):
            (tmp_path / "run.json").write_text(json.dumps({**record, **change}))
            if change:
                with pytest.raises(ValueError, match="RUN IDENTITY"):
                    tm.original(tmp_path, "ag_snaive96", {})
            else:
                assert tm.original(tmp_path, "ag_snaive96", {})[0]["run"] == record["run_id"]


# Test aggregation and past-only filling through the real snapshot loader with an event gap.
def test_causal_target_and_event_history(tmp_path):
    from benchmark.snapshot import load_snapshot

    origin = pd.Timestamp("2026-02-01")
    index = pd.date_range(origin - pd.Timedelta(days=28), periods=2689, freq="15min")
    values = np.full(len(index), 4.)
    values[-13:-3] = np.nan
    values[-3:] = [-2, 5, 8000]
    raw = pd.DataFrame({"created_at": index, "visitors_total": values}).dropna()
    raw.loc[len(index)] = [index[-2] + pd.Timedelta(minutes=2), 3]
    sha = write_raw_csv(raw, tmp_path / "raw.csv.gz")
    info = {"snapshot_id": "test", "sensors": {H: {"file": "raw.csv.gz", "sha256": sha}}}
    (tmp_path / "manifest.json").write_text(json.dumps(info))
    data = tm.Inputs.from_frames(load_snapshot(tmp_path), "chronos2", H)
    past, extras = data.window(origin)
    assert len(past) == 2688 and extras is None and past.index[-1] == origin - tasks.STEP
    assert past.iloc[-12:].tolist() == [4.] * 8 + [0., 0., 0., 5.]
    gap = series()
    gap.loc[ORIGIN - tasks.STEP] = np.nan
    assert tm.Inputs(gap).window(ORIGIN)[0].iloc[-1] == 3.


# The neighboring sensor has a real, extreme future value, absent from both permitted input views.
def test_weather_covariate_availability():
    target = series()
    times = target.index
    frames = {s: pd.DataFrame({"created_at": times, "temperature": target.to_numpy()})
              for s in tasks.set_stations("october")}
    data = tm.Inputs.from_frames(frames, "chronos2+stations", W)
    past, features = data.window(ORIGIN)
    assert list(features.attrs["future_columns"]) == list(covariates.SUN)
    assert features.iloc[-96:][list(covariates.SUN)].notna().all().all()
    neighbor = "temperature_FRAUENWALD_WEATHER_STATION"
    assert features[neighbor].iloc[-97] == 3 and features[neighbor].iloc[-96:].isna().all()
    check = tm.input_identity(past, features)
    changed = features.copy()
    changed[neighbor] = changed[neighbor].fillna(8000)
    with pytest.raises(ValueError, match="FUTURE"):
        tm.input_identity(past, changed)
    data.frame.loc[ORIGIN, "tod_cos"] = np.nan
    with pytest.raises(ValueError, match="KNOWN"):
        data.window(ORIGIN)
    assert check["target"] == tm.input_identity(past, None)["target"]


# Moirai must be dispatched using the dedicated interpreter. Reject unsupported and forged cells.
def test_roster_and_environment_dispatch():
    assert tm.interpreter("moirai2_small", H) == tm.ROOT / "venv-moirai/bin/python"
    assert tm.interpreter("ag_patchtst", H) == tm.ROOT / "venv-bench/bin/python"
    for name in ("toto", "chronos2+sun", "chronos2+stations", "ag_direct_tabular_tuned", "../../python"):
        with pytest.raises(ValueError, match="CELL"):
            tm.interpreter(name, H)
    with pytest.raises(ValueError, match="INTERPRETER"):
        tm.check_interpreter(Path("/tmp/untrusted/python"))


# Check the actual factory invocation and the singleton passed through the timing boundary.
def test_singleton_adapter_settings():
    fn = create_autospec(models.timesfm25_forecaster)
    seen = []

    # Capture the actual singleton boundary separately from the factory settings.
    def forecast(contexts: list, horizon: int, levels: tuple, seed: int) -> tuple:
        seen.append((len(contexts), len(contexts[0]), horizon, levels, seed))
        return Q, ["ok"]

    fn.return_value = forecast, {"batch_size": 1}
    with patch.object(models, "timesfm25_forecaster", fn):
        model, _ = tm.build_adapter("timesfm25")
        row = tm.call(model, tm.Inputs(series()), ORIGIN, False)
    fn.assert_called_once_with(*models.TIMESFM25, batch_size=1)
    assert row["status"] == "ok" and seen == [(1, 2688, 96, tasks.QUANTILE_LEVELS, 0)]


# The original values-only default is fitted on precisely the eligible pieces, never across the test boundary.
def test_training_cutoffs_and_defaults():
    history = series(days=65)
    history.iloc[20 * 96:22 * 96] = np.nan
    pieces, spec = tm.training_data("ag_patchtst", W, history)
    assert len(pieces) == 2 and pieces[-1].index[-1] == ORIGIN - tasks.STEP
    assert max(x.max() for x in pieces) == 3
    assert spec["tuning_days"] == 7 and spec["input_steps"] == 672
    assert spec["hyperparameters"] == models.PATCHTST
    with pytest.raises(ValueError, match="TRAINED"):
        tm.training_data("ag_patchtst_tuned", W, history)


# Restore via the public loader, then exercise the prediction path with a deliberately cache-sensitive double.
def test_frozen_predictor_restoration(tmp_path):
    class Predictor:
        # A cached forecast is intentionally different from a fresh prediction.
        def predict(self, data, random_seed, use_cache=True):
            array = np.zeros((96, 9)) if use_cache else Q[0]
            idx = pd.MultiIndex.from_product([["000000"], pd.date_range(ORIGIN, periods=96, freq="15min")])
            return pd.DataFrame(array, columns=[str(q) for q in tasks.QUANTILE_LEVELS], index=idx)

    loader = create_autospec(lambda path, require_version_match: None, return_value=Predictor())
    with patch.object(tm, "load_predictor", loader), patch.object(tm, "_batch_frame", lambda contexts: contexts):
        forecast = tm.restored(tmp_path)
        row = tm.call(forecast, tm.Inputs(series()), ORIGIN, False)
    loader.assert_called_once_with(tmp_path, require_version_match=True)
    assert row["status"] == "ok" and row["forecast_sha"] == hashlib.sha256(Q.astype("<f8").tobytes()).hexdigest()
    tm.check_restoration(row, [row, row])
    with pytest.raises(ValueError, match="RESTORATION"):
        tm.check_restoration(row, [row, dict(row, forecast_sha="f" * 64)])


# A malicious or replaced tree must fail before loading a pickle.
def test_predictor_tree_integrity(tmp_path):
    folder = tmp_path / "tree"
    folder.mkdir(mode=0o700)
    file = folder / "predictor.pkl"
    file.write_bytes(b"frozen")
    expected = tm.inventory(folder)
    file.write_bytes(b"changed")
    with pytest.raises(ValueError, match="PREDICTOR"):
        tm.verify_tree(folder, expected)
    file.unlink()
    external = tmp_path / "external"
    external.write_bytes(b"frozen")
    file.symlink_to(external)
    with pytest.raises(ValueError, match="UNSAFE"):
        tm.verify_tree(folder, expected)


# Increment the clock only for explicit synthetic work. Reporting must not leak into elapsed time.
def test_cold_warm_and_call_boundaries():
    now, events = [10], []
    data = tm.Inputs(series())
    window = data.window

    # Charge context construction to the simulated clock.
    def prepare(origin: pd.Timestamp) -> tuple:
        now[0] += 3
        return window(origin)

    # Lazy work makes only the warm-up longer.
    def predict(*args) -> tuple:
        now[0] += 50 if len(events) == 1 else 7
        return Q, ["ok"]

    # The factory has its own interval.
    def load() -> tuple:
        now[0] += 111
        return predict, {}

    # Deliberately make record keeping more expensive than forecasting.
    def record(row: dict) -> None:
        events.append(row)
        now[0] += 901

    with patch.object(data, "window", prepare):
        tm.measure(load, data, [ORIGIN, ORIGIN + pd.Timedelta(hours=6)], False, record, lambda: now[0])
    assert [(r["stage"], r["elapsed_ns"]) for r in events] == [
        ("cold", 111), ("warm", 53), ("measured", 10), ("measured", 10)]


# The scheduler has to request a new child for each cell and repeat, with counterbalanced session order.
def test_process_isolation_and_repeat_order():
    ordered = list(tm.CELLS)
    assert len(ordered) == len(set(ordered)) == 22
    a = list(tm.schedule("A"))
    b = list(tm.schedule("B"))
    for number, offset in enumerate((0, 7, 14), 1):
        rotation = ordered[offset:] + ordered[:offset]
        assert [(m, s) for rep, m, s in a if rep == number] == rotation
        assert [(m, s) for rep, m, s in b if rep == number] == rotation[::-1]
    assert len(a) == len(b) == 66
    assert tm.worker_command("moirai2_small", H)[0] == str(tm.ROOT / "venv-moirai/bin/python")


# Check worker declarations and native thread counts, plus the units in an actual cell summary.
def test_threads_and_process_memory():
    tm.check_threads({"n_jobs": 1}, [{"num_threads": 1}])
    for config, pools in (({"n_jobs": 2}, []), ({"hyperparameters": {"n_jobs": 2}}, []),
                          ({"torch_threads": 5}, []), ({}, [{"num_threads": 3}])):
        with pytest.raises(ValueError, match="THREAD"):
            tm.check_threads(config, pools)
    report = tm.summary([[10, 20], [20, 10], [10, 20]], [1, 2, 3], [4, 5, 6], [1, 2, 3 * 2**19])
    assert report["peak_mib"] == 1.5


# A bad origin is never silently retried, shortened or promoted to a successful prediction.
def test_failure_fallback_and_crossing_accounting():
    inputs = tm.Inputs(series())
    crossed = Q.copy()
    crossed[:, 0, :2] = [1, -2]
    attempts = [RuntimeError("private diagnostic"), (Q[:, :-1], ["ok"]), (Q * np.nan, ["ok"]),
                (Q, ["unexpected"]), (crossed, ["fallback"]), (Q, ["ok"])]

    # Consume exactly one attempted result per call, even on an exception.
    def forecast(*args) -> tuple:
        attempt = attempts.pop(0)
        if isinstance(attempt, Exception):
            raise attempt
        return attempt

    rows = [tm.call(forecast, inputs, ORIGIN, False) for _ in range(6)]
    assert [r["status"] for r in rows] == ["failed"] * 4 + ["fallback", "ok"]
    assert rows[-2]["crossed"] == rows[-2]["negative_lower"] == 1
    assert all(r["elapsed_ns"] >= 0 for r in rows) and not attempts
    assert "private diagnostic" not in repr(rows)
    assert tm.call(lambda *args: (Q, ["ok"]), inputs, ORIGIN, True)["status"] == "failed"
    malformed = tm.call(lambda *args: (Q, np.array(["ok", "ok"])), inputs, ORIGIN, False)
    assert malformed["status"] == "failed" and malformed["error"] == "status"


# Independently calculated medians, linear p90 and repeat spread including an asymmetric example.
def test_median_p90_and_repeat_spread():
    assert tm.percentiles(list(range(10, 0, -1))) == (5.5, 9.1)
    report = tm.summary([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], [1] * 3, [2] * 3, [3] * 3)
    assert report["median_ns"] == 6.5 and report["p90_ns"] == pytest.approx(10.9)
    assert report["spread_ns"] == 8 and report["relative_spread"] == pytest.approx(8 / 6.5)
    skew = tm.summary([[1, 2, 3], [4, 5, 6], [100, 200, 300]], [1] * 3, [2] * 3, [3] * 3)
    assert skew["median_ns"] == 5


# An exact boundary, a one-nanosecond miss, and reversed denominators.
def test_stability_threshold_and_denominator():
    assert tm.stable(100, 115) and tm.stable(100, 85)
    assert not tm.stable(100, 116) and not tm.stable(100, 84)
    assert not tm.stable(80, 94) and tm.stable(94, 80)
    assert not tm.stable(10**9, 1150000001)
    for invalid in (0, -1, np.inf, np.nan):
        assert not tm.stable(invalid, 10) and not tm.stable(10, invalid)


# A fixed synthetic outcome for the full input grid. Never load a model.
def synthetic(label: str) -> tuple[dict, list, dict]:
    times = [o.strftime(TIME_FORMAT) for o in pd.date_range(ORIGIN, periods=50, freq="6h")]
    identity = {"target": "e" * 64, "features": None, "missing": 0}
    lock = {"panel": {s: times for s in (W, H)},
            "inputs": {tm.cell(m, s): {o: identity for o in times} for m, s in tm.CELLS}}
    header = dict(label=label, run_id="a" * 32 if label == "A" else "b" * 32, lock="c" * 64,
                  predictors="d" * 64, environment={"system": "test"})
    rows = []
    for n, (rep, model, sensor) in enumerate(tm.schedule(label)):
        common = dict(model=model, sensor=sensor, repeat=rep, pid=100 + n,
                      worker=label.lower() + f"{n:031d}", rss_bytes=2**20, status="ok")
        rows.append(dict(common, stage="cold", elapsed_ns=900))
        values = Q * 0 if model == "ag_savg672" else Q
        result = tm.result(values, ["ok"], model == "ag_savg672")
        elapsed = 116 if label == "B" and model == "chronos2" and sensor == H else 100
        for i, origin in enumerate([times[0], *times]):
            rows.append(dict(common, **result, stage="measured" if i else "warm", origin=origin,
                             elapsed_ns=elapsed if i else 900, inputs=identity))
    return header, rows, lock


# Two differently labelled inputs are insufficient if they refer to the same attempt or different models.
def test_pair_completeness_and_identity():
    a, rows, lock = synthetic("A")
    b, other, _ = synthetic("B")
    tm.validate_pair(a, b)
    for bad in (a, dict(b, run_id=a["run_id"]), dict(b, predictors="f" * 64), dict(b, environment={})):
        with pytest.raises(ValueError):
            tm.validate_pair(a, bad)
    with pytest.raises(ValueError, match="GRID"):
        tm.parse_rows(rows[:-1], "A", lock)
    other[2]["inputs"] = {"target": "changed"}
    with pytest.raises(ValueError, match="INPUT"):
        tm.parse_rows(other, "B", lock)


# Ignore the first CPU sample only. Losing AC or a required condition stops the worker.
def test_power_load_and_interruption():
    quiet = "Processes: 420\nPID COMMAND %CPU\n1 launchd 0.1\n"
    busy = "Processes: 400\nPID COMMAND %CPU\n55 mediaanalysisd 117.2\n"
    tm.check_cpu(busy + quiet, set())
    tm.check_cpu(quiet + busy, {55})
    for text in (quiet + busy, quiet, quiet + "Processes: 4\n", quiet + "Processes: 4\nPID COMMAND %CPU\n3 job ?\n"):
        with pytest.raises(ValueError):
            tm.check_cpu(text, set())
    tm.check_machine("AC Power", True, 1, 11 * 2**30)
    for invalid in (("Battery Power", True, 1, 20), ("AC Power", False, 1, 20),
                    ("AC Power", True, 2, 20), ("AC Power", True, 1, 9)):
        with pytest.raises(ValueError):
            tm.check_machine(*invalid[:3], invalid[3] * 2**30)
    with pytest.raises(ValueError, match="BUDGET"):
        tm.check_budget(10, 20, 10, 30)
    with pytest.raises(ValueError, match="BUDGET"):
        tm.check_budget(1, 30, 10, 30)


# Finalization seals both raw rows and conditions, and never overwrites a previous attempt.
def test_output_collision_and_partial_readback(tmp_path):
    path = tm.destination(tmp_path / "run")
    header, rows, _ = synthetic("A")
    with tm.Journal(path, header) as journal:
        journal.record(rows[0])
    with pytest.raises(ValueError, match="INCOMPLETE"):
        tm.read_run(path)
    with patch.object(tm, "footprint", autospec=True, return_value=256 * 2**20):
        with pytest.raises(ValueError, match="BUDGET"):
            tm.read_run(path)
    with pytest.raises(FileExistsError):
        tm.destination(path)
    linked = tmp_path / "link"
    linked.symlink_to(path, target_is_directory=True)
    with pytest.raises(ValueError, match="UNSAFE"):
        tm.destination(linked / "other")
    assert not (path / "other").exists()


# End to end through the two raw CSVs. A stable overall median must never hide one unstable cell.
def test_complete_synthetic_pair(tmp_path):
    runs = []
    for label in "AB":
        header, rows, lock = synthetic(label)
        path = tm.destination(tmp_path / label)
        with tm.Journal(path, header) as journal:
            for row in rows:
                journal.record(row)
            journal.finish()
        runs.append(tm.read_run(path))
    reports = tm.compare_runs(*runs, lock)
    assert len(reports) == 22
    unstable = [k for k, v in reports.items() if not v["quotable"]]
    assert unstable == [tm.cell("chronos2", H)]
    flagged = reports[unstable[0]]
    assert flagged["difference"] == pytest.approx(.16)
    assert flagged["A"]["median_ns"] == 100 and flagged["B"]["p90_ns"] == 116
    assert flagged["A"]["count"] == 150
    file = tmp_path / "A/timings.csv"
    file.write_bytes(file.read_bytes()[:-50])
    with pytest.raises(ValueError, match="DIGEST"):
        tm.read_run(file.parent)


# Pressure or a deadline while a worker is alive must affect only its own process group.
def test_owned_worker_cleanup():
    worker = create_autospec(tm.subprocess.Popen, instance=True)
    worker.pid = 113
    worker.poll.return_value = None
    worker.wait.return_value = -15
    with patch.object(tm.os, "getpgid", return_value=113, autospec=True), \
            patch.object(tm.os, "killpg", autospec=True) as send:
        send.side_effect = [None, ProcessLookupError()]
        tm.stop_worker(worker)
    assert send.call_args_list[0].args == (113, tm.signal.SIGTERM)
    assert send.call_args_list[1].args == (113, 0)
    worker.wait.assert_called_once()
    with patch.object(tm.os, "getpgid", return_value=91, autospec=True), \
            patch.object(tm.os, "killpg", autospec=True) as send:
        with pytest.raises(ValueError, match="GROUP"):
            tm.stop_worker(worker)
        send.assert_not_called()


# A stale sample, a child pool or sustained competing load disqualifies a live run.
def test_monitor_policy_and_missing_samples():
    quiet = "Processes: 420\nPID COMMAND %CPU\n1 launchd 0.1\n"
    load = "Processes: 420\nPID COMMAND %CPU\n101 process one 51.3\n102 process two 48.8\n"
    assert tm.check_cpu(quiet + load, {101}) == pytest.approx(48.8)
    with pytest.raises(ValueError, match="SUSTAINED"):
        tm.check_cpu(quiet + load, set(), previous=100)
    tm.check_gap(4.99)
    with pytest.raises(ValueError, match="MONITOR"):
        tm.check_gap(11)
    with pytest.raises(ValueError, match="PARALLEL"):
        tm.check_children([{"pid": 456, "rss": 2**20}])


# Loading a model shows a Transformers progress bar. In the worker environment it must not start a lock tracker,
# because the monitor stops a run on any descendant.
@pytest.mark.skipif(importlib.util.find_spec("transformers") is None, reason="needs transformers")
def test_model_loading_bar_starts_no_child():
    code = ("import json, psutil; from transformers.utils.logging import tqdm; list(tqdm([1])); "
            "print(json.dumps([c.pid for c in psutil.Process().children(recursive=True)]))")
    done = subprocess.run([sys.executable, "-sB", "-c", code], env=tm.environment(), capture_output=True, text=True,
                          timeout=60, check=True)
    tm.check_children(json.loads(done.stdout))


# Every record of a stop names the guard that caused it. Other exceptions can carry private text: class only.
def test_stop_records_name_the_guard(tmp_path):
    job = json.dumps(dict(model="toto", sensor=W, mode="measure")).encode()
    seen = []
    for request in (job, b"private text"):
        read, write = os.pipe()
        stdin = io.TextIOWrapper(io.BytesIO(request + b"\n"))
        with patch.object(tm.sys, "stdin", stdin), pytest.raises(SystemExit):
            tm.worker(write)
        with os.fdopen(read) as channel:
            seen.append(json.loads(channel.read())["exception"])
    assert seen == ["GuardError: UNKNOWN CELL", "JSONDecodeError"]

    path = tm.destination(tmp_path / "run")
    with pytest.raises(ValueError, match="MONITOR GAP"), tm.Journal(path, {"label": "A"}):
        tm.check_gap(11)
    last = json.loads((path / "conditions.txt").read_text().splitlines()[-1])
    assert last["kind"] == "incomplete" and last["error"] == "GuardError: MONITOR GAP"

    target = series()
    target.loc[ORIGIN - tasks.STEP] = np.inf
    forecast = create_autospec(lambda contexts, horizon, levels, seed: None)
    assert tm.call(forecast, tm.Inputs(target), ORIGIN, False)["exception"] == "GuardError: INVALID HISTORY"

    # A foreign working directory stops the command line at its first guard, before it touches any path.
    options = ["--out", "x", "--lock", "x", "--expected-lock-sha256", "x", "--first", "x", "--second", "x"]
    done = subprocess.run([sys.executable, "-B", str(tm.ROOT / "scripts/time_models.py"), "compare", *options],
                          cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert done.returncode == 1
    assert "STOPPED COMPARE (GuardError: RUN FROM REPOSITORY WITH BENCH INTERPRETER)" in done.stderr


# Different raw values, even with internally consistent digests, and failed or fallback calls block a cell.
def test_divergence_and_failure_quarantine():
    a, left, lock = synthetic("A")
    b, right, _ = synthetic("B")
    right[2].update(tm.result(Q + .125, ["ok"], False))
    right[54]["status"] = "fallback"
    failed = right[106]
    for key in ("deciles", "forecast_sha", "crossed", "negative_lower", "negative_median"):
        del failed[key]
    failed.update(status="failed", error="exception", exception="MemoryError")
    report = tm.compare_runs((a, left), (b, right), lock)
    assert sum(not row["quotable"] for row in report.values()) == 4
    assert report[tm.cell(right[2]["model"], right[2]["sensor"])]["changed"] == [right[2]["origin"]]
    for row in (right[54], failed):
        observed = report[tm.cell(row["model"], row["sensor"])]["B"]
        assert observed["count"] == 149 and "median_ns" not in observed
        assert observed["issues"][0]["elapsed_ns"] == row["elapsed_ns"]
    right[2]["forecast_sha"] = "f" * 64
    with pytest.raises(ValueError, match="FORECAST DIGEST"):
        tm.parse_rows(right, "B", lock)


# The training process hands off a detached copy. A second process can verify it after original cleanup.
def test_detached_preparation_and_parity(tmp_path):
    import shutil

    data = tm.Inputs(series(days=65))
    items, spec = tm.training_data("ag_direct_tabular", W, data.target)
    config = dict(spec)
    historical = {"cutoff": ORIGIN.strftime(TIME_FORMAT), "items": len(items), "steps": sum(map(len, items)),
                  "first": items[0].index[0].strftime(TIME_FORMAT), "last": items[-1].index[-1].strftime(TIME_FORMAT),
                  "training_rows": sum(map(len, items)), "models": ["DirectTabular"]}
    source = {"fits": {W: historical}, "config": config}
    original = tmp_path / "temporary"
    (original / "predictor/models").mkdir(parents=True)
    (original / "predictor/models/tree").write_bytes(b"synthetic")
    (original / "predictor/predictor.pkl").write_bytes(b"metadata")

    # This closure stands in for the predictor still owned by the training worker.
    def live(contexts: list, horizon: int, levels: tuple, seed: int) -> tuple:
        assert len(contexts) == 1 and seed == 0
        return Q, ["ok"]

    live.workdir = type("Owned", (), {"name": str(original)})()
    trainer = create_autospec(lambda sensor, items, seed: None,
                              return_value=(live, {"models": ["DirectTabular"], "training_rows": historical["steps"]}))
    entry = models.Baseline(lambda: (trainer, spec), (14, 28), trained=True)
    tree = tmp_path / "saved"
    with patch.dict(models.TRAINED, ag_direct_tabular=entry), \
            patch.object(tm, "thread_state", autospec=True, return_value={}):
        receipt = tm.fit_predictor("ag_direct_tabular", W, data, ORIGIN, source, tree)
    trainer.assert_called_once()
    assert trainer.call_args.args[0] == W and trainer.call_args.args[2] == 0
    shutil.rmtree(original)
    tm.verify_tree(tree, receipt["tree"])
    assert (tree / "models/tree").is_file() and (tree / "models/tree").read_bytes() == b"synthetic"
    assert receipt["live"]["status"] == "ok" and tm.digest(receipt["tree"]) == receipt["tree_sha"]


# Binding to an independently supplied manifest digest must precede any trusted deserialization.
def test_sealed_manifest_trust_anchor(tmp_path):
    folder = tm.destination(tmp_path / "lock")
    content = {"role": "lock", "snapshot": "synthetic", "location": str(folder)}
    anchor = tm.seal(folder, content)
    assert tm.open_manifest(folder, anchor, "lock") == content
    edited = dict(content, snapshot="substitute")
    path = folder / "manifest.json"
    path.write_text(tm.canonical(edited) + "\n")
    (folder / "SHA256SUMS").write_text(tm.checksums(folder))
    with pytest.raises(ValueError, match="DIGEST"):
        tm.open_manifest(folder, anchor, "lock")


# Older Moirai sources predate the adapter's dependency receipt. Validate the current three extra packages.
def test_moirai_legacy_receipt():
    versions = {"uni2ts": "2.0.0", "jaxtyping": "0.3.8", "wadler_lindig": "0.1.7"}
    historical = {"device": "cpu", "torch_threads": 5, "outside_declared_pins": "unofficial"}
    with patch("importlib.metadata.version", autospec=True, side_effect=versions.__getitem__):
        actual = tm.effective_config("moirai2_small", historical)
    assert actual == dict(historical, torch_threads=1, no_deps_versions=versions)
    assert historical["torch_threads"] == 5 and "no_deps_versions" not in historical


# A rejected comparison must not change its inputs by reserving a child directory within a sealed attempt.
def test_destination_outside_sources(tmp_path):
    run = tm.destination(tmp_path / "first")
    lock = tm.destination(tmp_path / "lock")
    second = tm.destination(tmp_path / "second")
    for parent in (run, lock, second):
        out = parent / "comparison"
        args = tm.parser().parse_args(["compare", "--lock", str(lock), "--expected-lock-sha256", "d" * 64,
                                       "--first", str(run), "--second", str(second), "--out", str(out)])
        with patch.object(tm, "BENCH", Path(tm.sys.executable)), \
                patch.object(tm, "locked", autospec=True, side_effect=ValueError("UNVERIFIED")) as read:
            with pytest.raises(ValueError):
                tm.main(args)
        assert not out.exists()
        read.assert_not_called()


# An interrupted timing worker must leave a failed trace, with cleanup even in the middle of a quiet period.
def test_monitor_interrupts_active_worker(tmp_path):
    path = tm.destination(tmp_path / "timing")
    monitor = create_autospec(tm.Monitor, instance=True)
    monitor.scratch = tmp_path
    process = create_autospec(tm.subprocess.Popen, instance=True)
    process.pid = 415
    process.stdin = create_autospec(io.BytesIO, instance=True)
    process.stdout = create_autospec(io.BytesIO, instance=True)
    process.poll.return_value = None
    job = dict(model="ag_snaive96", sensor=W, repeat=1, mode="measure")
    with tm.Journal(path, {"label": "A"}) as journal:
        monitor.event = journal.event
        with patch.object(tm.subprocess, "Popen", autospec=True, return_value=process) as launch, \
                patch.object(tm, "messages", autospec=True, side_effect=ValueError("AC LOST")), \
                patch.object(tm, "stop_worker", autospec=True) as cleanup:
            with pytest.raises(ValueError, match="AC LOST"):
                tm.launch(job, monitor, journal)
        cleanup.assert_called_once_with(process)
        assert launch.call_args.kwargs["start_new_session"] is True
        assert launch.call_args.kwargs["env"]["OMP_THREAD_LIMIT"] == "1"
    with pytest.raises(ValueError, match="INCOMPLETE"):
        tm.read_run(path)
    assert [json.loads(line)["kind"] for line in (path / "conditions.txt").read_text().splitlines()] == [
        "start", "launch", "exit", "incomplete"]


# Exercise the supplement's actual selection and support checks with a tempting duplicate of the reference.
def test_report_supplement_boundary(tmp_path):
    report = {"period": "test", "snapshot": tm.SNAPSHOT, "reference": ["ag_snaive96", 28],
              "runs": {m: tm.ROSTER[m] for m in ("ag_snaive96", "ag_savg672")}}
    (tmp_path / "report.json").write_text(json.dumps(report))
    for name in ("cells.csv", "failures.csv", "relative.csv"):
        (tmp_path / name).write_bytes(b"synthetic")
    path = tmp_path / "skill.csv"
    with path.open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow("metric horizon_steps model context group n_sensors skill".split())
        for model in report["runs"]:
            for group, n in (("weather", 3), ("halls", 2), ("parking", 1)):
                writer.writerow(["MASE", 96, model, "28d", group, n, 0.3])
                writer.writerow(["MASE", 24, model, "28d", group, n, 12.0])
    with patch.object(tm, "verify_files", autospec=True, return_value={}):
        accepted = tm.report_source(tmp_path, "supplement")
        assert [r["model"] for r in accepted["skill"]] == ["ag_savg672"] * 3
        assert all(r["skill"] == "0.3" for r in accepted["skill"])
        path.write_text(path.read_text().replace("halls,2,", "halls,1,"))
        with pytest.raises(ValueError, match="SKILL SUPPORT"):
            tm.report_source(tmp_path, "supplement")


# A failed import, missing cache or budget stop must prevent the first model and reap the setup process.
def test_font_setup_failure_and_cleanup(tmp_path):
    args = tm.argparse.Namespace(max_seconds=1800, max_mib=4096)
    for mode in ("missing", "failed", "deadline"):
        scratch = tm.destination(tmp_path / mode)
        monitor = tm.Monitor(tmp_path, scratch, args, lambda *a, **k: None, 0)
        process = create_autospec(tm.subprocess.Popen, instance=True)
        process.returncode = 1 if mode == "failed" else 0
        process.poll.side_effect = [None, 0] if mode == "deadline" else [process.returncode]

        # A failed setup may still leave a file behind.
        def start(*args, **kwargs):
            if mode == "failed":
                (scratch / "mpl" / "fontlist-v123.json").write_text("{}")
            return process

        with patch.object(tm.subprocess, "Popen", autospec=True, side_effect=start), \
                patch.object(monitor, "tick", autospec=True, side_effect=ValueError("BUDGET EXHAUSTED")), \
                patch.object(tm.time, "sleep", autospec=True), \
                patch.object(tm, "stop_worker", autospec=True) as cleanup:
            with pytest.raises(ValueError, match="BUDGET" if mode == "deadline" else "FONT CACHE"):
                monitor.prepare_fonts()
        cleanup.assert_called_once_with(process)


# Drive every scheduled worker through the real controller, event journal and final readback.
# In-memory subprocess messages replace the model environments. The machine and clock are synthetic.
def test_controller_trace_and_missing_worker(tmp_path):
    header, rows, lock = synthetic("A")
    runtime = {"versions": {"venv-moirai": {"packages": [["uni2ts", "2.0.0"], ["jaxtyping", "1"],
                                                          ["wadler-lindig", "2"]]}}}
    lock.update(runtime=runtime, release={"commit": "synthetic"}, fingerprints={"plan": "1" * 64},
                sources={m: {"config": {}} for m in tm.ROSTER})
    clock = [0.]
    threads = {"worker_count": 1, "observable": [{"num_threads": 1}], "torch_threads": 1, "torch_interop": 1}
    args = tm.argparse.Namespace(run_label="A", max_seconds=3600, max_mib=256, lock=tmp_path / "lock",
                                 expected_lock_sha256=header["lock"], predictors=tmp_path / "trained",
                                 expected_predictors_sha256=header["predictors"])
    path = tm.destination(tmp_path / "run")
    scratch = tm.destination(tmp_path / "scratch")
    requests = []

    # Advance only the simulated preflight clock.
    def sleep(seconds):
        clock[0] += seconds

    # No actual power, pressure, disk, process or temperature queries.
    def sample(folder, cpu, initial):
        reading = dict(power="AC Power", external=['"ExternalConnected" = Yes', '"ExternalChargeCapable" = Yes'],
                       pressure=1, free=12 * 2**30, swap="0", df="test")
        if initial:
            reading.update(arch="arm64", hardware=f"Apple M3 Pro {18 * 2**30}")
        if cpu:
            reading["top"] = "Processes: 3\nPID COMMAND %CPU\n1 launchd 0.1\n" * 2
        return reading

    # A fresh process object returns one complete cell and the expected worker messages.
    def stream(process, monitor):
        job = json.loads(process.stdin.write.call_args.args[0])
        pos = len(requests)
        requests.append(job)
        yield dict(kind="ready", threads=threads, baseline_rss_bytes=90, rss_bytes=100,
                   executable=str(tm.interpreter(job["model"], job["sensor"])))
        for i, original in enumerate(rows[pos * 52:pos * 52 + 52]):
            row = dict(original, worker=job["worker"], pid=process.pid, utc=tm.utc())
            if i == 0:
                row["config"] = {}
                if row["model"] == "moirai2_small":
                    row["config"] = dict(torch_threads=1, no_deps_versions={
                        "uni2ts": "2.0.0", "jaxtyping": "1", "wadler_lindig": "2"})
                if row["model"] == "timesfm25":
                    row["config"] = {"batch_size": 1}
                if row["model"] == "ag_direct_tabular":
                    row["config"] = dict(tuning_days=0, holdout_steps=0, train_min_past=0)
            yield dict(kind="row", row=row)
            if i in (0, 1, 51):
                yield dict(kind="threads", stage=row["stage"], threads=threads)
        yield {"kind": "done"}

    process = create_autospec(tm.subprocess.Popen, instance=True)
    process.stdin = create_autospec(io.BytesIO, instance=True)
    process.stdout = create_autospec(io.BytesIO, instance=True)
    process.pid = 415
    process.returncode = process.poll.return_value = 0

    # On a cold cache the first Lightning import would start font discovery inside the model worker.
    def spawn(command, **kwargs):
        cache = Path(kwargs["env"]["MPLCONFIGDIR"])
        assert cache == scratch / "mpl"
        fonts = cache / "fontlist-v123.json"
        if command[-1] == "import matplotlib.font_manager":
            assert not requests and kwargs["start_new_session"]
            assert kwargs["stdout"] == kwargs["stderr"] == subprocess.DEVNULL
            fonts.write_text("{}")
        else:
            assert fonts.is_file(), "font discovery would run inside the worker"
        return process

    with patch.object(tm.subprocess, "Popen", autospec=True, side_effect=spawn) as launch, \
            patch.object(tm, "messages", autospec=True, side_effect=stream), \
            patch.object(tm, "conditions", autospec=True, side_effect=sample), \
            patch.object(tm, "memory", autospec=True, return_value={"children": []}), \
            patch.object(tm, "group_gone", autospec=True), \
            patch.object(tm, "runtime", autospec=True, return_value=runtime), \
            patch.object(tm, "release", autospec=True, return_value=lock["release"]), \
            patch.object(tm, "locked", autospec=True, return_value=lock), \
            patch.object(tm, "prepared", autospec=True), \
            patch.object(tm, "time", autospec=True) as timer:
        timer.sleep.side_effect = sleep
        timer.monotonic.side_effect = lambda: clock[0]
        timer.monotonic_ns.side_effect = range(1, 3000)
        tm.run(args, lock, path, scratch, 0)
    assert launch.call_count == 1 + len(requests)
    assert len(requests) == len({j["worker"] for j in requests}) == 66
    assert [(j["repeat"], j["model"], j["sensor"]) for j in requests] == list(tm.schedule("A"))
    receipt, observed = tm.read_run(path)
    assert len(observed) == 3432
    assert sum(r["stage"] == "measured" for r in observed) == 3300
    tm.check_attempt(receipt, observed, lock, header["lock"])
    events = receipt["events"]
    setup, = [e for e in events if e["kind"] == "font_cache"]
    assert setup["elapsed_ns"] > 0
    absent = [e for e in events if e["kind"] != "font_cache"]
    with pytest.raises(ValueError, match="FONT CACHE"):
        tm.check_attempt(dict(receipt, events=absent), observed, lock, header["lock"])
    # A CPU sample from before setup cannot count toward the idle minute.
    late = absent.copy()
    late.insert(next(i for i, e in enumerate(late) if e["kind"] == "launch"), setup)
    with pytest.raises(ValueError, match="IDLE WINDOW"):
        tm.check_attempt(dict(receipt, events=late), observed, lock, header["lock"])
    ready = next(e for e in events if e["kind"] == "ready")
    ready["baseline_rss_bytes"] = 0
    with pytest.raises(ValueError, match="STARTUP"):
        tm.check_attempt(receipt, observed, lock, header["lock"])
    ready["baseline_rss_bytes"] = 90
    next(e for e in events if e["kind"] == "exit")["code"] = 1
    with pytest.raises(ValueError, match="LIFECYCLE"):
        tm.check_attempt(receipt, observed, lock, header["lock"])


# A failure before the adapter starts still belongs to the attempted origin and must have elapsed evidence.
def test_nonfinite_input_stops_before_prediction():
    target = series()
    target.loc[ORIGIN - tasks.STEP] = np.inf
    forecast = create_autospec(lambda contexts, horizon, levels, seed: None, return_value=(Q, ["ok"]))
    row = tm.call(forecast, tm.Inputs(target), ORIGIN, False, iter([73, 101]).__next__)
    assert row["status"] == "failed" and row["elapsed_ns"] == 28 and row["origin"] == ORIGIN.strftime(TIME_FORMAT)
    forecast.assert_not_called()


# Exercise the real timing callback with a synthetic prepared predictor and no model imports.
@pytest.fixture
def prepared_job(tmp_path):
    header, _, lock = synthetic("A")
    key = tm.cell("ag_patchtst", W)
    inputs = tm.Inputs(series(days=30))
    origin = lock["panel"][W][0]
    identity = tm.input_identity(*inputs.window(ORIGIN))
    lock["panel"][W] = [origin]
    lock["inputs"][key] = {origin: identity}
    lock.update(plan={"A": [[1, "ag_patchtst", W]]}, paths={"snapshot": "synthetic"},
                sources={"ag_patchtst": {"config": {}}})
    job = dict(model="ag_patchtst", sensor=W, mode="measure", worker="a" * 32, repeat=1,
               label="A", lock="synthetic", lock_sha=header["lock"])
    live = dict(origin=origin, inputs=identity, status="ok", **tm.result(Q, ["ok"], False))
    resident = type("Resident", (), {"rss": 32000})()
    process = type("Process", (), {"memory_info": lambda self: resident})
    fake_psutil = type("Psutil", (), {"Process": process})
    usage = type("Usage", (), {"ru_maxrss": 64000})()
    with patch.dict(tm.sys.modules, {"psutil": fake_psutil}), \
            patch.object(tm.resource, "getrusage", autospec=True, return_value=usage), \
            patch.object(tm.sys, "platform", "darwin"), patch.object(tm.sys, "executable", str(tm.BENCH)), \
            patch.object(tm, "initialize", autospec=True), patch.object(tm, "locked", autospec=True, return_value=lock), \
            patch.object(tm, "snapshot", autospec=True, return_value={}), \
            patch.object(tm.Inputs, "from_frames", autospec=True, return_value=inputs), \
            patch.object(tm, "tree_for_job", autospec=True,
                         return_value=(tmp_path, dict(config={}, live=live, tree={}))), \
            patch.object(tm, "thread_state", autospec=True, return_value={}), \
            patch.object(tm, "restored", autospec=True) as restore, \
            patch.object(tm, "verify_tree", autospec=True), \
            patch.object(tm, "fit_predictor", autospec=True) as train:
        yield job, restore
        train.assert_not_called()


# A byte-identical restored predictor must also reproduce its live first forecast inside each timing process.
def test_timing_rechecks_prepared_reference(prepared_job):
    job, restore = prepared_job
    changed = create_autospec(lambda contexts, horizon, levels, seed: None, return_value=(Q + 1, ["ok"]))
    restore.return_value = changed
    messages = []
    with pytest.raises(ValueError, match="REFERENCE"):
        tm.execute_job(job, lambda kind, **fields: messages.append((kind, fields)))
    assert changed.call_count == 1
    assert messages[0][1].get("baseline_rss_bytes") == 32000 and messages[0][1]["rss_bytes"] == 64000
    assert [payload["row"]["stage"] for kind, payload in messages if kind == "row"] == ["cold", "warm"]


# A failed restore has no configuration. Preserve its safe cause in both the cold row and the worker error.
def test_cold_load_failure_reaches_worker(prepared_job, tmp_path):
    job, restore = prepared_job
    restore.side_effect = FileNotFoundError("private predictor path")
    stdin = io.TextIOWrapper(io.BytesIO((json.dumps(job) + "\n").encode()))
    channel = tmp_path / "messages"
    with channel.open("xb") as out, patch.object(tm.sys, "stdin", stdin), pytest.raises(SystemExit) as stop:
        tm.worker(os.dup(out.fileno()))
    assert stop.value.code == 1
    restore.assert_called_once()
    text = channel.read_text()
    assert "private predictor path" not in text
    messages = [json.loads(line) for line in text.splitlines()]
    assert [m["kind"] for m in messages] == ["ready", "row", "error"]
    row = messages[1]["row"]
    assert row["stage"] == "cold" and row["status"] == "failed" and row["elapsed_ns"] >= 0
    assert row["exception"] == "FileNotFoundError"
    assert messages[-1]["exception"] == row["exception"]


# A regenerated checksum list cannot authorize an additional file in a signed source lock.
def test_unexpected_files_in_lock(tmp_path):
    path = tm.destination(tmp_path / "lock")
    anchor = tm.seal(path, {"role": "lock", "location": str(path)})
    (path / "untracked.bin").write_bytes(b"unexpected")
    (path / "SHA256SUMS").write_text(tm.checksums(path))
    with pytest.raises(ValueError, match="CONTENTS"):
        tm.open_manifest(path, anchor, "lock")


# Preparation is strictly fit/exit/restore for four cells. Both the trees and the trace belong to the seal.
def test_four_fit_handoff_and_trace(tmp_path):
    lock = {"runtime": {"os": "fixture"}, "release": {"commit": "fixture"}}
    args = tm.argparse.Namespace(max_seconds=1800, max_mib=4096, lock=tmp_path / "lock",
                                 expected_lock_sha256="b" * 64)
    folder = tm.destination(tmp_path / "prepared")
    scratch = tm.destination(tmp_path / "work")
    calls = []
    reference = dict(origin=ORIGIN.strftime(TIME_FORMAT), status="ok", inputs={"target": "t"},
                     **tm.result(Q, ["ok"], False))

    # The next worker can access only its detached directory and authenticated fit receipt.
    def launch(job, monitor):
        preflight.assert_called_once_with(monitor)
        key = tm.cell(job["model"], job["sensor"])
        calls.append((job["mode"], key))
        answer = {"worker": f"{len(calls):032x}", "pid": len(calls)}
        if job["mode"] == "fit":
            tree = folder / key
            tree.mkdir()
            (tree / "predictor.pkl").write_bytes(key.encode())
            files = tm.inventory(tree)
            return dict(answer, receipt={"tree": files, "tree_sha": tm.digest(files), "live": reference})
        fit = tm.trusted_json(folder / f"{key}.json", job["fit_sha"])
        assert fit["cell"] == key and fit["worker"] != answer["worker"]
        tm.verify_tree(folder / key, fit["tree"])
        return dict(answer, attempts=[reference, reference])

    with patch.object(tm, "launch", autospec=True, side_effect=launch), \
            patch.object(tm.Monitor, "preflight", autospec=True) as preflight, \
            patch.object(tm.Monitor, "tick", autospec=True), \
            patch.object(tm, "runtime", autospec=True, return_value=lock["runtime"]), \
            patch.object(tm, "release", autospec=True, return_value=lock["release"]):
        anchor = tm.prepare(args, lock, folder, scratch, tm.time.monotonic())
    assert calls == [(stage, tm.cell(m, s)) for m in ("ag_direct_tabular", "ag_patchtst")
                     for s in (W, H) for stage in ("fit", "restore")]
    assert len(tm.prepared(folder, anchor, args.expected_lock_sha256, lock)["cells"]) == 4
    (folder / "conditions.txt").write_bytes(b"replaced")
    (folder / "SHA256SUMS").write_text(tm.checksums(folder))
    with pytest.raises(ValueError, match="TRACE"):
        tm.prepared(folder, anchor, args.expected_lock_sha256, lock)


# Repository-local blobs still need byte verification. Arbitrary external links stay invalid.
def test_checkpoint_bytes_and_cache_links(tmp_path):
    name = "chronos2"
    repo, rev, filename = models.ZERO_SHOT[name].weights
    cache = tmp_path / ".cache/huggingface/hub" / ("models--" + repo.replace("/", "--"))
    path = cache / "snapshots" / rev
    path.mkdir(parents=True)
    (cache / "blobs").mkdir()
    sha = hashlib.sha256(b"weights").hexdigest()
    pin = dict(repo=repo, revision=rev, filename=filename, sha256=sha)
    blob = cache / "blobs" / sha
    blob.write_bytes(b"weights")
    (path / filename).symlink_to(blob)
    (path / "config.json").write_bytes(b"{}")
    with patch.object(Path, "home", autospec=True, return_value=tmp_path), \
            patch.dict(tm.CONFIG_SHA, {name: hashlib.sha256(b"{}").hexdigest()}):
        tm.check_cache(name, pin)
        blob.write_bytes(b"replacement")
        with pytest.raises(ValueError, match="CHECKPOINT CONTENT"):
            tm.check_cache(name, pin)
        outside = tmp_path / "outside"
        outside.write_bytes(b"weights")
        (path / filename).unlink()
        (path / filename).symlink_to(outside)
        with pytest.raises(ValueError, match="CHECKPOINT CONTENT"):
            tm.check_cache(name, pin)


# The shared store uses a second link and a storage key distinct from the pinned content hash.
def test_shared_checkpoint_blob(tmp_path):
    name = "chronos2"
    repo, rev, filename = models.ZERO_SHOT[name].weights
    hub = tmp_path / ".cache/huggingface/hub"
    cache = hub / ("models--" + repo.replace("/", "--"))
    snapshot = cache / "snapshots" / rev
    snapshot.mkdir(parents=True)
    (cache / "blobs").mkdir()
    sha = hashlib.sha256(b"weights").hexdigest()
    pin = dict(repo=repo, revision=rev, filename=filename, sha256=sha)
    key = hashlib.sha256(b"storage key").hexdigest()
    shared = hub / "blobs" / key[:2] / key
    shared.parent.mkdir(parents=True)
    shared.write_bytes(b"weights")
    blob = cache / "blobs" / sha
    entry = snapshot / filename
    entry.symlink_to(f"../../blobs/{sha}")
    blob.symlink_to(f"../../blobs/{key[:2]}/{key}")
    (snapshot / "config.json").write_bytes(b"{}")
    with patch.object(Path, "home", autospec=True, return_value=tmp_path), \
            patch.dict(tm.CONFIG_SHA, {name: hashlib.sha256(b"{}").hexdigest()}):
        tm.check_cache(name, pin)
        shared.write_bytes(b"replacement")
        with pytest.raises(tm.GuardError, match="CHECKPOINT CONTENT"):
            tm.check_cache(name, pin)
        shared.write_bytes(b"weights")

        # Even the same approved layout cannot put a configuration in the shared store.
        config = snapshot / "config.json"
        config_blob = cache / "blobs" / tm.CONFIG_SHA[name]
        config_key = hashlib.sha256(b"config key").hexdigest()
        config_file = hub / "blobs" / config_key[:2] / config_key
        config_file.parent.mkdir(exist_ok=True)
        config.rename(config_file)
        config_blob.symlink_to(f"../../blobs/{config_key[:2]}/{config_key}")
        config.symlink_to(f"../../blobs/{config_blob.name}")
        with pytest.raises(tm.GuardError, match="CHECKPOINT CONTENT"):
            tm.check_cache(name, pin)
        config.unlink()
        config_file.rename(config)

        # A direct shortcut bypasses the repository's pinned blob.
        entry.unlink()
        entry.symlink_to(shared)
        with pytest.raises(tm.GuardError, match="CHECKPOINT CONTENT"):
            tm.check_cache(name, pin)
        entry.unlink()
        entry.symlink_to(f"../../blobs/{sha}")

        # Matching bytes in another shard or behind an extra link are insufficient.
        wrong = hub / "blobs" / "ff" / key
        wrong.parent.mkdir(exist_ok=True)
        wrong.write_bytes(b"weights")
        blob.unlink()
        blob.symlink_to(f"../../blobs/ff/{key}")
        with pytest.raises(tm.GuardError, match="CHECKPOINT CONTENT"):
            tm.check_cache(name, pin)
        blob.unlink()
        blob.symlink_to(f"../../blobs/{key[:2]}/{key}")
        shared.unlink()
        shared.symlink_to(wrong)
        with pytest.raises(tm.GuardError, match="UNSAFE PATH"):
            tm.check_cache(name, pin)


# A full synthetic lock includes every recipe and retains the original sensor-specific time grids.
def test_prospective_lock_full_grid(tmp_path):
    frames = {}
    for sensor, task in tasks.TASKS.items():
        start, end = tasks.period_bounds(task, "test")
        index = pd.date_range(start - pd.Timedelta(days=29), end, freq=tasks.STEP)
        frames[sensor] = pd.DataFrame({"created_at": index, task.column: np.arange(len(index), dtype=float)})
    paths = {k: tmp_path / k for k in ("results", "snapshot", "supplement", "canonical", "checkpoints")}
    eligible = {s: tasks.candidate_origins(tasks.TASKS[s], "test") for s in (W, H)}

    # Exclude eight issues late in the weather period. Forecast outcomes are deliberately absent.
    def source(path, model, series):
        valid = {W: eligible[W][:-8] if model == "chronos2+stations" else eligible[W]}
        if "+" not in model:
            valid[H] = eligible[H]
        return {"run": tm.ROSTER[model]}, valid

    with patch.object(tm, "original", autospec=True, side_effect=source), \
            patch.object(tm, "snapshot", autospec=True, return_value=frames), \
            patch.object(tm, "report_source", autospec=True, return_value={}), \
            patch.object(tm, "checkpoints", autospec=True, return_value={}), \
            patch.object(tm, "runtime", autospec=True, return_value={}), \
            patch.object(tm, "release", autospec=True, return_value={}):
        lock = tm.create_lock(paths)
    assert lock["panel_sha"] == "d522768b3536f0d68e289110d4f34960e5d6dee6b668c5af3f672c26cbf855c6"
    assert len(lock["inputs"]) == 22 and sum(map(len, lock["inputs"].values())) == 1100
    assert len(lock["common"][W]) == 213 and len(lock["common"][H]) == 221
    assert lock["panel"][H][0] == "2026-02-01T00:00:00.000000"
    assert lock["panel"][W][-1] == "2026-08-18T06:00:00.000000"
    for origin in lock["panel"][W]:
        identities = [lock["inputs"][tm.cell(m, W)][origin] for m in tm.ROSTER]
        assert len({v["target"] for v in identities}) == 1
        assert len({v["features"] for v in identities}) == 3
    assert tm.digest(lock["inputs"]) == lock["fingerprints"]["inputs"]
