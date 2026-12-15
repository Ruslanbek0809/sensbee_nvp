# Verify stored onboarding inputs using tiny runner-format fixtures, with no model weights or network.

import hashlib
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from benchmark import onboarding_inputs, runner, tasks
from benchmark.models import CHRONOS2, MOIRAI2_SMALL
from benchmark.models.mask_models import recent_mask_forecaster
from benchmark.onboarding_inputs import _recipe, load_inputs
from benchmark.snapshot import sha256_file, write_raw_csv


# Stand in for a pinned model with the runner's last-value check on a synthetic, increasing series.
@pytest.fixture(scope="module")
def source(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    tmp_path = tmp_path_factory.mktemp("source")
    snapshot = tmp_path / "snapshot"
    times = pd.date_range("2026-08-01", "2026-10-01", freq="15min", inclusive="left")
    raw = pd.DataFrame({"created_at": times, "temperature": np.arange(len(times))})
    digest = write_raw_csv(raw, snapshot / "raw/W.csv.gz")
    manifest = {"snapshot_id": "sensbee-2026-10-01", "until": "2026-10-01T00:00:00",
                "sensors": {"W": {"file": "raw/W.csv.gz", "sha256": digest}}}
    manifest["sensors"]["Z"] = manifest["sensors"]["W"]
    (snapshot / "manifest.json").write_text(json.dumps(manifest))
    roster = {"W": tasks.SensorTask("temperature", "AVG", "regular", "2026-09-29", "2026-10-01")}
    roster["Z"] = tasks.SensorTask("temperature", "AVG", "regular", "2026-09-29", "2026-10-01",
                                    exclusions=(("2026-09-28", "2026-10-01", "outage"),))
    params = {"model_id": CHRONOS2[0], "revision": CHRONOS2[1], "point_only": False, "cross_learning": False,
              "library": "chronos-forecasting", "dtype": "float32", "device": "cpu", "context_length": 8192,
              "batch_size": 256, "torch_threads": 5}
    code = {"dirty": False, "commit": "a" * 40, "repo": "sensbee_nvp"}
    with patch.object(runner, "git_state", autospec=True, return_value=code):
        for day in (1, 2):
            runner.run(runner.naive_forecaster, "chronos2", snapshot, tmp_path, tasks=roster,
                       context_days=(day,), run_id=f"run{day}", model_params=params)
    return tmp_path, roster


# Every corruption is applied to an isolated copy of the runner output.
@pytest.fixture
def inputs(source, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    root, roster = source
    monkeypatch.setattr(tasks, "TASKS", roster)
    return root / "snapshot", *(shutil.copytree(root / run, tmp_path / run) for run in ("run1", "run2"))


# Original October records predate task sets, stride, pooled fits and seasonal history metadata.
def test_combines_legacy_and_current_sources_with_hashes(inputs):
    snapshot, left, right = inputs
    record = json.loads((left / "run.json").read_text())
    for key in ("task_set", "validity_context_days", "origin_stride", "trained", "pooled", "covariates"):
        del record[key]
    del record["counts"]["W"]["evaluated"]
    del record["tasks"]["W"]["season_start"], record["tasks"]["W"]["train_start"]
    (left / "run.json").write_text(json.dumps(record))
    records, metrics, forecasts, sources = load_inputs([right, left], snapshot, "october")
    assert records["chronos2"]["context_days"] == [1, 2]
    assert records["chronos2"]["empty_cells"] == {("Z", "1d"): "run1", ("Z", "2d"): "run2"}
    assert len(metrics) == 2 * 5 * 3 and len(forecasts) == 2 * 5 * 96
    assert set(forecasts["run_id"]) == set(metrics["run_id"]) == set(sources) == {"run1", "run2"}
    assert metrics["scale"].eq(96).all()
    assert sources["run1"]["hashes"]["metrics.csv"] == sha256_file(left / "metrics.csv")


# Pin the complete synthetic artifact set before each corruption, independently of the loader.
def _fingerprint(folder: Path) -> str:
    hashes = {f.name: sha256_file(f) for f in folder.iterdir()}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# Bind only the synthetic copies to test fingerprints. Keep the production identities and real file hashing.
@pytest.fixture
def moirai_pair(inputs, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    snapshot, left, right = inputs
    old = left.rename(left.parent / "2026-10-13T140108Z_moirai2_small")
    new = right.rename(right.parent / "2026-12-15T031843Z_moirai2_small")
    locks = {}
    for folder in (old, new):
        path = folder / "run.json"
        record = json.loads(path.read_bytes())
        params = dict(library="uni2ts", model_id=MOIRAI2_SMALL[0], revision=MOIRAI2_SMALL[1], point_only=False,
                      patch=16, num_predict_token=4, max_seq_len=512, device="cpu", dtype="float32",
                      batch_size=64, torch_threads=5, outside_declared_pins="unofficial")
        if folder == old:
            for key in ("task_set", "origin_stride", "trained", "pooled", "covariates"):
                del record[key]
        else:
            params["no_deps_versions"] = {"uni2ts": "2.0.0", "jaxtyping": "0.2.38", "wadler_lindig": "0.1.7"}
        record.update(run_id=folder.name, model="moirai2_small", model_params=params, model_info={"uni2ts": "2.0.0"})
        path.write_text(json.dumps(record))
        locks[folder.name] = _fingerprint(folder)
    monkeypatch.setattr(onboarding_inputs, "MOIRAI_LOCKS", locks)
    return snapshot, old, new


# The historical source has no auxiliary version record. Its modern partner must never supply it retroactively.
def test_moirai_legacy_provenance(moirai_pair) -> None:
    snapshot, old, new = moirai_pair
    before = {f: f.read_bytes() for folder in (old, new) for f in folder.iterdir()}
    records, metrics, forecasts, sources = load_inputs([new, old], snapshot, "october")
    assert records["moirai2_small"]["context_days"] == [1, 2]
    assert set(metrics.run_id) == set(forecasts.run_id) == set(sources) == {old.name, new.name}
    for folder in (old, new):
        source = sources[folder.name]
        raw = json.loads(before[folder / "run.json"])
        for key in ("model_params", "model_info", "code", "context_days"):
            assert source[key] == raw[key]
        assert source["hashes"] == {f.name: sha256_file(f) for f in folder.iterdir()}
    note = sources[old.name]["comparison_exception"]
    assert note["partner"] == new.name and note["missing"] == "model_params.no_deps_versions"
    assert note["unverified_versions"] == ["jaxtyping", "wadler_lindig"]
    assert "validation smoke" in note["evidence"] and note["outside_declared_pins"] is True
    assert json.loads(json.dumps(sources, sort_keys=True, allow_nan=False)) == sources
    assert "comparison_exception" not in sources[new.name]
    assert load_inputs([old, new], snapshot, "october")[3] == sources
    assert "comparison_exception" not in load_inputs([old], snapshot, "october")[3][old.name]
    assert all(f.read_bytes() == data for f, data in before.items())
    # Sorting paths must also work when the new source is encountered first.
    moved = shutil.copytree(new, new.parent / "0" / new.name)
    assert load_inputs([old, moved], snapshot, "october")[3] == sources


# Even equivalent decoded data and an updated self-reported forecast digest cannot replace the approved bytes.
@pytest.mark.parametrize("index", [1, 2])
@pytest.mark.parametrize("filename", ["run.json", "metrics.csv", "origins.csv", "forecasts.csv.gz"])
def test_moirai_file_locks(moirai_pair, index: int, filename: str) -> None:
    snapshot, old, new = moirai_pair
    folder = moirai_pair[index]
    path = folder / filename
    if filename == "forecasts.csv.gz":
        data = bytearray(path.read_bytes())
        data[4] ^= 1  # Change the gzip timestamp without changing any forecast.
        path.write_bytes(data)
        meta = folder / "run.json"
        record = json.loads(meta.read_bytes())
        record["forecasts_sha256"] = sha256_file(path)
        meta.write_text(json.dumps(record))
    else:
        path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="MOIRAI SOURCE LOCK"):
        load_inputs([old, new], snapshot, "october")


# A clean replacement with the same settings still has no authorization to supply the missing provenance.
@pytest.mark.parametrize("replace_old", [True, False])
def test_moirai_replacement_partner(moirai_pair, replace_old: bool) -> None:
    snapshot, old, new = moirai_pair
    replaced, kept = (old, new) if replace_old else (new, old)
    other = replaced.rename(replaced.parent / "replacement")
    path = other / "run.json"
    record = json.loads(path.read_bytes())
    if replace_old:
        record["model_params"] = json.loads((new / "run.json").read_bytes())["model_params"]
    path.write_text(json.dumps({**record, "run_id": other.name}))
    with pytest.raises(ValueError, match="UNAPPROVED MOIRAI PARTNER"):
        load_inputs([kept, other], snapshot, "october")


# Keep scope checks independent of the dataset and recipe checks in the outer loader.
@pytest.mark.parametrize("population,model", [("external", "moirai2_small"), ("january", "moirai2_small"),
                                              ("october", "chronos2")])
def test_moirai_lock_scope(moirai_pair, population: str, model: str) -> None:
    _, old, _ = moirai_pair
    record = json.loads((old / "run.json").read_bytes())
    record["model"] = model
    hashes = {f.name: sha256_file(f) for f in old.iterdir()}
    with pytest.raises(ValueError, match="MOIRAI SOURCE LOCK"):
        onboarding_inputs._check_moirai_lock(record, population, hashes)


# Re-pin intentionally invalid synthetic metadata to prove that a digest alone never establishes compatibility.
@pytest.mark.parametrize("case,error", [
    ("missing", "DEPENDENCY"), ("extra", "DEPENDENCY"), ("partial", "DEPENDENCY"), ("changed", "DEPENDENCY"),
    ("backfill", "DEPENDENCY"), ("uni2ts", "DEPENDENCY"), ("batch_size", "INCOMPATIBLE"),
    ("torch_threads", "INCOMPATIBLE"), ("other", "INCOMPATIBLE"), ("overlap", "OVERLAPPING"),
    ("revision", "PIN"), ("dtype", "FORECAST PARAMETERS"), ("dirty", "CLEAN COMMIT"),
])
def test_moirai_settings_guards(moirai_pair, case: str, error: str) -> None:
    snapshot, old, new = moirai_pair
    folder = old if case in ("backfill", "uni2ts") else new
    path = folder / "run.json"
    record = json.loads(path.read_bytes())
    params = record["model_params"]
    if case == "missing":
        del params["no_deps_versions"]
    elif case == "extra":
        params["no_deps_versions"]["other"] = "1"
    elif case == "partial":
        del params["no_deps_versions"]["jaxtyping"]
    elif case == "changed":
        params["no_deps_versions"]["wadler_lindig"] = "0.1.8"
    elif case == "backfill":
        params["no_deps_versions"] = json.loads((new / "run.json").read_bytes())["model_params"]["no_deps_versions"]
    elif case == "uni2ts":
        record["model_info"]["uni2ts"] = "2.0.1"
    elif case == "overlap":
        record = json.loads((old / "run.json").read_bytes())
        record.update(run_id=new.name, model_params=params)
        for name in ("origins.csv", "metrics.csv", "forecasts.csv.gz"):
            shutil.copyfile(old / name, new / name)
    elif case == "dirty":
        record["code"]["dirty"] = True
    else:
        params[case] = {"revision": "b" * 40, "dtype": "float64"}.get(case, 1)
    path.write_text(json.dumps(record))
    onboarding_inputs.MOIRAI_LOCKS[folder.name] = _fingerprint(folder)
    with pytest.raises(ValueError, match=error):
        load_inputs([old, new], snapshot, "october")


# A directory supplied twice and a separate run covering the same context are different provenance errors.
@pytest.mark.parametrize("repeat", [True, False], ids=["duplicate-id", "overlap"])
def test_refuses_ambiguous_merge(inputs, repeat):
    snapshot, left, _ = inputs
    other = left
    if not repeat:
        other = shutil.copytree(left, left.parent / "other")
        record = json.loads((other / "run.json").read_text())
        (other / "run.json").write_text(json.dumps({**record, "run_id": "other"}))
    with pytest.raises(ValueError, match="DUPLICATE RUN" if repeat else "OVERLAP"):
        load_inputs([left, other], snapshot, "october")


# Tamper with an otherwise valid run. Rehash changed forecasts to exercise checks beyond the file digest.
@pytest.mark.parametrize("case, message", [
    ("commit", "CLEAN"), ("snapshot", "SNAPSHOT"), ("period", "PERIOD"), ("seed", "SEED"),
    ("pin", "PIN"), ("task", "TASK"), ("settings", "SETTINGS"), ("counts", "COUNTS"),
    ("calendar", "CALENDAR"), ("digest", "HASH"), ("target", "TARGET"), ("scale", "SCALE"),
    ("score", "SCORES"), ("missing-step", "STEP"), ("duplicate-prefix", "PREFIX"),
    ("failed", "STATUS"), ("comparator", "COMPARATOR"), ("time", "TIMESTAMP"),
    ("toto", "UNAPPROVED"), ("stations96", "UNAPPROVED"), ("mask", "MASK"), ("cross", "PARAMETERS"),
    ("model-settings", "INCOMPATIBLE"), ("stride", "FULL GRID"), ("windows", "VALIDITY"),
])
def test_rejects_inconsistent_source(inputs, case, message):
    snapshot, left, right = inputs
    record = json.loads((left / "run.json").read_text())
    if case == "toto":
        record["model"] = "toto"
    elif case == "stations96":
        record["model"] = "chronos2+stations96"
    elif case == "mask":
        record["model"] = "mask0_chronos2_t0.3+cal_open"
        record["covariates"] = {"set": "cal_open", "kind": "visitors", "groups": ["calendar", "open"], "oracle": False}
        record["model_params"] = {"base": record["model_params"], "threshold": 0.1, "point_only": False,
                                  "base_model": "chronos2", "rule": "every quantile = 0 where open_share < threshold"}
    elif case == "cross":
        record["model_params"]["cross_learning"] = True
    elif case == "model-settings":
        record["model_params"]["batch_size"] = 1
    elif case == "stride":
        record["origin_stride"] = 2
    elif case == "windows":
        record["validity_context_days"].remove(28)
    elif case == "commit":
        record["code"]["dirty"] = True
    elif case == "snapshot":
        record["snapshot"]["manifest_sha256"] = "0" * 64
    elif case == "period":
        record["period"] = "validation"
    elif case == "seed":
        record["seed"] = 1
    elif case == "pin":
        record["model_params"]["revision"] = "b" * 40
    elif case == "task":
        record["tasks"]["W"]["test_start"] = "2026-09-28"
    elif case == "settings":
        record["settings"]["scale_days"] = 7
    elif case == "counts":
        record["counts"]["W"]["evaluated"] -= 1
    elif case == "calendar":
        frame = pd.read_csv(left / "origins.csv")
        frame.iloc[1:].to_csv(left / "origins.csv", index=False)
    elif case == "digest":
        record["forecasts_sha256"] = "f" * 64
    elif case in ("scale", "score", "duplicate-prefix"):
        frame = pd.read_csv(left / "metrics.csv")
        if case == "duplicate-prefix":
            frame = pd.concat([frame, frame.iloc[:1]])
        else:
            frame.loc[0, "scale" if case == "scale" else "SQL"] += 1
        frame.to_csv(left / "metrics.csv", index=False)
    elif case == "comparator":
        record["model"] = "ag_naive"
        record["model_params"] = {"library": "autogluon.timeseries", "model": "Naive", "point_only": False,
                                  "hyperparameters": {"max_ts_length": None, "use_fallback_model": False, "n_jobs": 1}}
        frame = pd.read_csv(left / "forecasts.csv.gz")
        frame.loc[0, frame.columns.str.startswith("q")] += 1
        record["forecasts_sha256"] = write_raw_csv(frame, left / "forecasts.csv.gz")
    else:
        frame = pd.read_csv(left / "forecasts.csv.gz")
        if case == "time":
            frame.loc[0, "timestamp"] = frame.loc[1, "timestamp"]
        elif case == "target":
            frame.loc[0, "y"] += 1
        elif case == "failed":
            frame.loc[1, "status"] = "failed"
        else:
            frame = frame.iloc[1:]
        record["forecasts_sha256"] = write_raw_csv(frame, left / "forecasts.csv.gz")
    (left / "run.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match=message):
        load_inputs([left, right] if case == "model-settings" else [left], snapshot, "october")


# Preserve failed origins with missing forecasts and scores, alongside scored fallback windows.
def test_preserves_failed_and_fallback_windows(inputs):
    snapshot, left, _ = inputs
    record = json.loads((left / "run.json").read_text())
    record["counts"]["W"]["contexts"]["1d"].update(ok=3, failed=1, fallback=1)
    frame = pd.read_csv(left / "forecasts.csv.gz")
    frame.loc[:95, "status"] = "failed"
    frame.loc[:95, frame.columns.str.startswith("q")] = np.nan
    frame.loc[96:191, "status"] = "fallback"
    record["forecasts_sha256"] = write_raw_csv(frame, left / "forecasts.csv.gz")
    (left / "run.json").write_text(json.dumps(record))
    metrics = pd.read_csv(left / "metrics.csv")
    metrics.loc[:2, "status"] = "failed"
    metrics.loc[:2, "MAE":"COV80"] = np.nan
    metrics.loc[3:5, "status"] = "fallback"
    metrics.to_csv(left / "metrics.csv", index=False)
    _, m, f, _ = load_inputs([left], snapshot, "october")
    assert m.status.value_counts().to_dict() == {"ok": 9, "fallback": 3, "failed": 3}
    assert f.status.value_counts().to_dict() == {"ok": 288, "fallback": 96, "failed": 96}
    assert m.loc[m.status == "failed", "MASE"].isna().all()
    assert m.loc[m.status == "fallback", "MASE"].notna().all()


# A January label must not repurpose the exploratory snapshot or move the scheduled cutoff.
@pytest.mark.parametrize("cutoff", ["2026-10-01", "2027-01-03"])
def test_rejects_wrong_january_snapshot(inputs, cutoff):
    snapshot, left, _ = inputs
    manifest = json.loads((snapshot / "manifest.json").read_text())
    manifest.update(snapshot_id=f"sensbee-{cutoff}", until=f"{cutoff}T00:00:00")
    copy = left.parent / "other-snapshot"
    shutil.copytree(snapshot, copy)
    (copy / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="WRONG SNAPSHOT"):
        load_inputs([left], copy, "january")


# Start with the actual builder's metadata. A key alone cannot identify how a profile was computed.
@pytest.mark.parametrize("profile", [None, "share of all training days with visitors"])
def test_recent_mask_requires_the_context_profile(inputs, profile: str | None) -> None:
    _, left, _ = inputs
    record = json.loads((left / "run.json").read_text())
    base = record["model_params"]
    _, params = recent_mask_forecaster(lambda: (runner.naive_forecaster, base), 0.3, "chronos2")
    record.update(model="mask0_chronos2_recent_t0.3", context_days=[28], model_params=params)
    assert _recipe(record) == "visitors"
    params["profile"] = profile
    with pytest.raises(ValueError, match="MASK"):
        _recipe(record)


# The runner writes a single line ending for metrics and only a forecast header when every candidate is excluded.
@pytest.fixture
def excluded_run(inputs, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    snapshot, left, _ = inputs
    roster = {"Z": tasks.TASKS["Z"]}
    monkeypatch.setattr(tasks, "TASKS", roster)
    record = json.loads((left / "run.json").read_text())
    with patch.object(runner, "git_state", autospec=True, return_value=record["code"]):
        directory = runner.run(runner.naive_forecaster, "chronos2", snapshot, left.parent, tasks=roster,
                               context_days=(1, 2), run_id="excluded", model_params=record["model_params"])
    return snapshot, directory


# The report must see explicit zero-origin cells and typed empty data, never a fabricated score.
def test_all_excluded_run_retains_unavailable_cells(excluded_run) -> None:
    snapshot, directory = excluded_run
    records, metrics, forecasts, sources = load_inputs([directory], snapshot, "october")
    assert records["chronos2"]["empty_cells"] == {("Z", "1d"): "excluded", ("Z", "2d"): "excluded"}
    assert sources["excluded"]["counts"]["Z"]["reasons"] == {"excluded": 5}
    assert metrics.empty and forecasts.empty
    for frame in (metrics, forecasts):
        assert pd.api.types.is_datetime64_any_dtype(frame.origin)
    assert pd.api.types.is_integer_dtype(metrics.horizon_steps) and pd.api.types.is_integer_dtype(forecasts.step)
    assert pd.api.types.is_float_dtype(metrics.MASE) and pd.api.types.is_float_dtype(forecasts["q0.5"])


# A truncated file and a rehashed incomplete forecast schema are not valid empty runner output.
@pytest.mark.parametrize("corrupt", ["metrics", "forecasts"])
def test_all_excluded_run_checks_empty_files(excluded_run, corrupt: str) -> None:
    snapshot, directory = excluded_run
    if corrupt == "metrics":
        (directory / "metrics.csv").write_bytes(b"")
    else:
        forecasts = directory / "forecasts.csv.gz"
        frame = pd.read_csv(forecasts).drop(columns="q0.2")
        record = json.loads((directory / "run.json").read_text())
        record["forecasts_sha256"] = write_raw_csv(frame, forecasts)
        (directory / "run.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="EMPTY " + corrupt.upper()):
        load_inputs([directory], snapshot, "october")


# Identical blank metrics must be rejected when even one sensor has eligible origins.
def test_headerless_metrics_require_no_valid_origins(inputs) -> None:
    snapshot, left, _ = inputs
    (left / "metrics.csv").write_bytes(b"\n")
    with pytest.raises(ValueError, match="MISSING METRICS"):
        load_inputs([left], snapshot, "october")
