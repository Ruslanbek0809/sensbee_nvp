# Reproducible, offline single-origin cost measurements. Run --help for the four separate stages.
# Treat the two externally verified manifest digests as trust anchors. Never accept a predictor
# or its expected digest from an untrusted party. AutoGluon loads executable pickle content.
import argparse
import base64
import csv
import hashlib
import json
import logging
import math
import os
import platform
import random
import re
import resource
import selectors
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
# Progress bars stay off. A Transformers bar takes a multiprocessing lock, and check_children would refuse its tracker.
CONTROLS = {
    "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TRANSFORMERS_OFFLINE": "1", "PYTHONNOUSERSITE": "1", "PYTHON_DOTENV_DISABLED": "1",
    "PYTHONHASHSEED": "0", "TOKENIZERS_PARALLELISM": "false", "CUDA_VISIBLE_DEVICES": "",
    **{key: "1" for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS", "LOKY_MAX_CPU_COUNT")},
}
if __name__ == "__main__":
    os.environ.update(CONTROLS)
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from benchmark import covariates, models, tasks
from benchmark.models.autogluon_models import _batch_frame, _quantiles, worker_count
from benchmark.onboarding_inputs import SETTINGS, _calendar
from benchmark.snapshot import MANIFEST_NAME, TIME_FORMAT, load_snapshot, sha256_file

logger = logging.getLogger(__name__)
WEATHER = "MANEBACH_WEATHER_STATION"
HALL = "EISHALLE"
SENSORS = (WEATHER, HALL)
TRAINED = ("ag_direct_tabular", "ag_patchtst")
BENCH = ROOT / "venv-bench/bin/python"
MOIRAI = ROOT / "venv-moirai/bin/python"
SNAPSHOT = {"id": "sensbee-2026-10-01",
            "manifest_sha256": "9e091e7b88ba2ed3891437b7edbdf7f7e0b29c4e5529f98bbdd93376a26a9366"}
PANEL_SHA = "d522768b3536f0d68e289110d4f34960e5d6dee6b668c5af3f672c26cbf855c6"
# Each source digest covers a canonical JSON object of relative filenames and their SHA-256 digests.
RUN_FILES = ("run.json", "origins.csv", "metrics.csv", "forecasts.csv.gz")
REPORT_FILES = ("report.json", "skill.csv", "cells.csv", "failures.csv", "relative.csv")
SOURCES = {
    "2026-10-05T232134Z_ag_snaive96": "e4fdf9d9193801591a7365def4f68de116b330077ec8ae80074107250307a425",
    "2026-11-13T230723Z_ag_savg672": "7e0bf7eae810e79b8b230891007f8045ad3aac2988bd6e09828755cd118a9ebf",
    "2026-10-05T233334Z_sf_mstl_arima": "a251364483db711459de4453aa4d04a46e930088c2a420089c1450c50e56dcbc",
    "2026-10-13T104630Z_chronos2": "5f8dcc0908eb4521fb12feb2bb3aed885ca8933fc3450969e50f1c1b24098fe8",
    "2026-10-07T171009Z_chronos_bolt_base": "b2f7b3fd752b5f2bc58d4806a0952b11d95e73901d150e667669251f4a45008c",
    "2026-10-12T175317Z_timesfm25": "23faeb8bb6c06b457d99b298228c96da9948c3cb545739b58337ade008706149",
    "2026-10-12T193127Z_tirex": "44be55c68e0b27bd8b2dd9ec7579de2b703aae4e3042e2a337741599fe84bfee",
    "2026-10-13T140108Z_moirai2_small": "d7cea083ffcb1c62c7b2996a871b368ea5fa91f3a8cb871b0fb2fe1d87730542",
    "2026-10-14T224219Z_chronos2+sun": "643f228b561b77b97f5ce7885e450372a95b04a1be41ef9713517b8cfe9db903",
    "2026-10-14T225056Z_chronos2+stations": "a0372b381b395cb83bef5e8db6f91e4ac02acba63439639f8cf7b3909353e49a",
    "2026-10-14T030021Z_ag_direct_tabular": "5261aedb1912606318d6784fbcbbfde2e729aa0abc64fbecf3b7ec55804dd9cb",
    "2026-10-14T095310Z_ag_patchtst": "083dbce29c864995d11f8085a47f1b993ce63a8ca2df50ceecb77aaa34250f7e",
}
REPORTS = {
    "canonical": "84e4354e7399cc11d6e052328687f1137689cf4eb10c936ace5e98e2343d9ada",
    "supplement": "69a5153cd86c980410551b7c2425e906e6c1f5ea3f414f502902cb32e488bdb8",
}
CHECKPOINT_SHA = "67c2f4e21f03de494cea814c29c821b42bec81619ea690917b7aa489a8a19e73"
CONFIG_SHA = {
    "chronos2": "ef1143bfdc9c0376d9a056eefca46cb4b1ec3d0ffacd541ff56feb40fb708031",
    "chronos_bolt_base": "46f7e7e695569f67b06178faa4f236c281392945aa2d1bdf844442e57155530b",
    "timesfm25": "cd3315b760d5cc7e278d7afdf41b897031ced888fc6c115bd9b3ac0ea2c47408",
    "moirai2_small": "6b74b03c8ec199fabc352c0203465958142ca468183da68549652734836f853d",
}
ROSTER = {run.split("_", 1)[1]: run for run in SOURCES}
CELLS = tuple((m, s) for m in ROSTER for s in SENSORS if s == WEATHER or "+" not in m)
PANEL_SIZE = 50
STEPS = 28 * 96
MIB = 2**20


# A refused check. Its message is always fixed text from this file, so it is safe to record.
class GuardError(ValueError):
    pass


# Fail closed even under optimized Python.
def require(condition: bool, message: str) -> None:
    if not condition:
        raise GuardError(message)


# Name the guard that stopped the work. Other exceptions may carry private text, so record only their class.
def failure(error: BaseException) -> str:
    name = type(error).__name__
    return f"{name}: {error}" if isinstance(error, GuardError) else name


# Use one serialization for fingerprints, records and equality across processes.
def canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


# Identify structured values independently of dict insertion order.
def digest(value: object) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


# UTC event timestamps have an explicit offset. Historical observation timestamps use naive UTC.
def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


# Check every existing component, including links hidden by a subsequent "..".
def safe(path: Path) -> Path:
    current = Path(path.anchor or Path.cwd())
    for part in path.parts[bool(path.anchor):]:
        current = current.parent if part == ".." else current / part
        require(not current.is_symlink(), "UNSAFE PATH")
    return current


# Require one regular, unlinked file before reading any serialized input.
def regular(path: Path) -> Path:
    path = safe(path)
    require(path.is_file() and path.stat().st_nlink == 1, "UNSAFE FILE")
    return path


# Allocate an empty, owner-only directory without creating or replacing parents.
def destination(path: Path) -> Path:
    path = safe(path)
    require(path.parent.is_dir() and not path.is_relative_to(ROOT), "UNSAFE DESTINATION")
    path.mkdir(mode=0o700)
    return path


# Verify a fixed source bundle against a digest external to the bundle.
def verify_files(directory: Path, names: tuple | list, expected: str) -> dict:
    hashes = {name: sha256_file(regular(directory / name)) for name in names}
    require(digest(hashes) == expected, "SOURCE HASH MISMATCH")
    return hashes


# Use only stable registry names and sensor identifiers in keys and directory names.
def cell(model: str, sensor: str) -> str:
    require((model, sensor) in CELLS, "UNKNOWN CELL")
    return f"{model}__{sensor}"


# Counterbalance process order while keeping each origin list chronological.
def schedule(label: str) -> Iterator[tuple[int, str, str]]:
    require(label in ("A", "B"), "INVALID SESSION")
    for repeat, offset in enumerate((0, 7, 14), 1):
        rotation = CELLS[offset:] + CELLS[:offset]
        for model, sensor in rotation if label == "A" else reversed(rotation):
            yield repeat, model, sensor


# The onboarding verifier compares all counts and the entire table, including rejected candidates.
def calendar(directory: Path, record: dict, series: dict) -> dict:
    return _calendar(directory, record, tasks.TASKS, series)


# Intersect full calendars, never sets of successful forecasts or independently truncated samples.
def intersection(valid: dict, sensor: str) -> pd.DatetimeIndex:
    require(set(valid) == set(CELLS), "INCOMPLETE CALENDARS")
    calendars = []
    for (model, name), index in valid.items():
        if name == sensor:
            require(index.is_monotonic_increasing and index.is_unique and not index.hasnans, "CALENDAR ORDER")
            calendars.append(set(index))
    return pd.DatetimeIndex(sorted(set.intersection(*calendars)))


# Lock the first fifty common issues of each sensor.
def common_panel(valid: dict) -> dict:
    panel = {s: intersection(valid, s)[:PANEL_SIZE] for s in SENSORS}
    require(all(len(index) == PANEL_SIZE for index in panel.values()), "TOO FEW COMMON ORIGINS")
    return panel


# Serialize in sensor order, including microseconds and the final LF.
def panel_sha(panel: dict) -> str:
    raw = "".join(f"{s},{origin.strftime(TIME_FORMAT)}\n" for s in SENSORS for origin in panel[s])
    return hashlib.sha256(raw.encode()).hexdigest()


# Verify the manifest before following any of its filenames. The loader checks every raw hash.
def snapshot(path: Path) -> dict:
    manifest = regular(path / MANIFEST_NAME)
    require(sha256_file(manifest) == SNAPSHOT["manifest_sha256"], "SNAPSHOT HASH")
    info = json.loads(manifest.read_bytes())
    require(info["snapshot_id"] == SNAPSHOT["id"], "SNAPSHOT ID")
    for entry in info["sensors"].values():
        regular(path / entry["file"])
    return load_snapshot(path)


# Prepare shared series once per worker. Only the two supported weather recipes receive features.
@dataclass
class Inputs:
    target: pd.Series
    frame: pd.DataFrame | None = None
    kinds: dict | None = None

    # Reuse the runner's station list, cutoff and feature construction.
    @classmethod
    def from_frames(cls, frames: dict, model: str, sensor: str) -> "Inputs":
        cell(model, sensor)
        task = tasks.TASKS[sensor]
        target = tasks.target_series(frames[sensor], task)
        if "+" not in model:
            return cls(target)
        start, end = tasks.period_bounds(task, "test")
        frame, kinds, _ = covariates.build(model.split("+")[1], sensor, frames, target, task, start,
                                           (start - pd.Timedelta(days=28), end), tasks.set_stations("october"))
        expected = dict.fromkeys(covariates.SUN, "known")
        if model.endswith("+stations"):
            expected.update({f"temperature_{s}": "past" for s in tasks.set_stations("october") if s != sensor})
        require(kinds == expected and list(frame) == list(kinds), "UNEXPECTED FEATURES")
        return cls(target, frame, kinds)

    # Timed, including all per-issue forward fills, masks and reindexing.
    def window(self, origin: pd.Timestamp) -> tuple[pd.Series, pd.DataFrame | None]:
        past = tasks.context_window(self.target, origin, STEPS)
        require(len(past) == STEPS and past.index[-1] == origin - tasks.STEP and
                np.isfinite(past.to_numpy()).all(), "INVALID HISTORY")
        if self.frame is None:
            return past, None
        return past, covariates.covariate_window(self.frame, self.kinds, origin, past.index)

    # Preserve observed shares before the window's authorized past-only fill.
    def coverage(self, index: pd.DatetimeIndex) -> dict:
        if self.frame is None:
            return {}
        return self.frame.reindex(index).notna().mean().to_dict()


# Fingerprint indexed values with a missing mask so distinct NaN payloads compare equally.
def indexed(frame: pd.DataFrame) -> str:
    values = frame.to_numpy(dtype="<f8", copy=True)
    mask = np.isnan(values)
    values[mask] = 0
    schema = {"columns": list(frame), "types": [str(t) for t in frame.dtypes], "shape": values.shape,
              "time": "UTC ns <i8", "data": "row-major <f8", "mask": "row-major uint8"}
    h = hashlib.sha256(canonical(schema).encode())
    h.update(frame.index.as_unit("ns").asi8.astype("<i8").tobytes())
    h.update(mask.tobytes())
    h.update(values.tobytes())
    return h.hexdigest()


# Validate the actual adapter inputs outside the timer. Past-only future rows must all be blank.
def input_identity(past: pd.Series, features: pd.DataFrame | None) -> dict:
    expected = pd.date_range(past.index[0], periods=STEPS + 96, freq=tasks.STEP)
    require(past.index.equals(expected[:STEPS]) and np.isfinite(past.to_numpy()).all(), "INVALID TARGET")
    info = {"target": indexed(past.to_frame(name="target")), "features": None, "missing": 0}
    if features is not None:
        known = list(covariates.SUN)
        neighbors = [f"temperature_{s}" for s in tasks.set_stations("october") if s != WEATHER]
        require(features.index.equals(expected) and list(features) in (known, known + neighbors), "FEATURE SCHEMA")
        require(features.attrs.get("future_columns") == known, "FUTURE COLUMNS")
        require(np.isfinite(features[known].to_numpy()).all(), "KNOWN VALUE MISSING")
        other = features.drop(columns=known)
        require(other.iloc[STEPS:].isna().all().all(), "PAST-ONLY FUTURE VALUE")
        require(not np.isinf(other.to_numpy()).any(), "INVALID NEIGHBOR")
        info.update(features=digest([indexed(features), known]), missing=int(other.iloc[:STEPS].isna().sum().sum()))
    return info


# No rounding at the boundary. The first run alone supplies the denominator.
def stable(a: float, b: float) -> bool:
    if not (math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0):
        return False
    return 20 * abs(Fraction(a) - Fraction(b)) <= 3 * Fraction(a)


# Whitelist the interpreter by the venv entry path. Both venv symlinks may resolve to the same binary.
def check_interpreter(path: Path) -> None:
    require(Path(os.path.abspath(path)) == MOIRAI and MOIRAI.is_file(), "MOIRAI INTERPRETER")


# Only the fixed roster can request a worker.
def interpreter(model: str, sensor: str) -> Path:
    cell(model, sensor)
    return MOIRAI if model == "moirai2_small" else BENCH


# Children inherit neither credentials nor alternate caches, Python paths or library overrides.
def environment() -> dict:
    return {**CONTROLS, "HOME": str(Path.home()), "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "LC_ALL": "C", "TZ": "UTC", "HF_HOME": str(Path.home() / ".cache/huggingface"),
            "PYTHONDONTWRITEBYTECODE": "1", "GIT_OPTIONAL_LOCKS": "0"}


# Keep temporary files and the font cache local to this preparation or timing session.
def worker_environment(scratch: Path) -> dict:
    return {**environment(), "TMPDIR": str(scratch), "MPLCONFIGDIR": str(scratch / "mpl"),
            "NUMBA_CACHE_DIR": str(scratch / "numba"), "JOBLIB_TEMP_FOLDER": str(scratch)}


# Run a fixed utility without shell interpretation. Never write child diagnostics to the artifacts.
def command(*args: str, timeout: int = 10) -> str:
    return subprocess.run(args, cwd=ROOT, env=environment(), stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, timeout=timeout, check=True).stdout.strip()


# Bind research to a clean checkout containing the measured script.
def release() -> dict:
    git = ("/usr/bin/git", "-C", str(ROOT))
    require(not command(*git, "status", "--porcelain", "--untracked-files=all"), "DIRTY RELEASE")
    command(*git, "ls-files", "--error-unmatch", "scripts/time_models.py")
    revision = command(*git, "rev-parse", "HEAD")
    require(re.fullmatch("[a-f0-9]{40}", revision), "UNKNOWN RELEASE")
    return {"commit": revision, "script": sha256_file(Path(__file__))}


# Query only installed distribution metadata. No imports across the two numerical environments.
def runtime() -> dict:
    probe = ("import importlib.metadata as m,json,sys; print(json.dumps([sys.prefix, sys.version,"
             "sorted((d.name.lower(), d.version) for d in m.distributions())]))")
    versions = {}
    for python in (BENCH, MOIRAI):
        prefix, version, packages = json.loads(command(str(python), "-IB", "-c", probe))
        require(Path(prefix) == python.parents[1] and version.startswith("3.13."), "INTERPRETER MISMATCH")
        installed = dict(packages)
        require(installed.get("autogluon.timeseries") == "1.6.3" and installed.get("gluonts") == "0.17.0",
                "TRAINING ENVIRONMENT")
        if python == MOIRAI:
            require(installed.get("uni2ts") == "2.0.0", "UNOFFICIAL MOIRAI ENVIRONMENT")
        versions[python.parents[1].name] = {"python": version, "packages": packages,
                                           "executable_sha": sha256_file(python)}
    return {"versions": versions, "controls": CONTROLS, "platform": platform.platform(),
            "machine": platform.machine(), "moirai_outside_declared_pins": True}


# Allow only the pinned repository blob's second hop into the shared, sharded weight store.
def shared_weight(cache: Path, entry: Path, checksum: str, resolved: Path) -> bool:
    if not entry.is_symlink() or os.readlink(entry) != f"../../blobs/{checksum}":
        return False
    blob = safe(cache / "blobs") / checksum
    key = resolved.name
    if not blob.is_symlink() or not re.fullmatch(r"[0-9a-f]{64}", key):
        return False
    return (os.readlink(blob) == f"../../blobs/{key[:2]}/{key}"
            and safe(cache.parent / "blobs" / key[:2] / key) == resolved)


# Pin the actual bytes. Only weights may use the shared store, never config.json.
def check_cache(model: str, spec: dict) -> None:
    repo, revision, filename = models.ZERO_SHOT[model].weights
    require((repo, revision, filename) == (spec["repo"], spec["revision"], spec["filename"]), "MODEL PIN")
    cache = safe(Path.home() / ".cache/huggingface/hub" / ("models--" + repo.replace("/", "--")))
    location = safe(cache / "snapshots" / revision)
    expected = {filename: spec["sha256"]}
    if model in CONFIG_SHA:
        expected["config.json"] = CONFIG_SHA[model]
    require({p.name for p in location.iterdir()} <= set(expected) | {"README.md", ".gitattributes"},
            "UNEXPECTED CHECKPOINT FILE")
    for name, checksum in expected.items():
        entry = location / name
        resolved = entry.resolve(strict=True)
        allowed = resolved.is_relative_to(cache) or (
            name == filename and shared_weight(cache, entry, checksum, resolved))
        require(allowed and resolved.is_file() and sha256_file(resolved) == checksum, "CHECKPOINT CONTENT")


# Exclude all other entries from the trusted inventory, including models outside the controlled roster.
def checkpoints(path: Path) -> dict:
    require(sha256_file(regular(path)) == CHECKPOINT_SHA, "CHECKPOINT INVENTORY")
    wanted = {*CONFIG_SHA, "tirex"}
    result = {}
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            name = row["model"]
            if name in wanted:
                require(name not in result, "DUPLICATE CHECKPOINT")
                spec = {k: row[k] for k in ("repo", "revision", "filename", "sha256")}
                check_cache(name, spec)
                result[name] = {**spec, "config_sha256": CONFIG_SHA.get(name)}
    require(set(result) == wanted, "MISSING CHECKPOINT")
    return result


# Pin the historical accuracy sources separately from the timing population.
def report_source(path: Path, role: str) -> dict:
    hashes = verify_files(path, REPORT_FILES, REPORTS[role])
    report = json.loads((path / "report.json").read_bytes())
    require(report["reference"] == list(models.REFERENCE) and report["snapshot"] == SNAPSHOT
            and report["period"] == "test", "REPORT IDENTITY")
    selected = {m: r for m, r in ROSTER.items() if (m == "ag_savg672") == (role == "supplement")}
    require(all(report["runs"].get(m) == r for m, r in selected.items())
            and report["runs"]["ag_snaive96"] == ROSTER["ag_snaive96"], "REPORT SOURCE")
    support = {"weather": 3, "halls": 2, "parking": 1}
    expected = {(m, g) for m in selected for g in support if "+" not in m or g == "weather"}
    rows = []
    with (path / "skill.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            key = row["model"], row["group"]
            if ((row["metric"], row["horizon_steps"], row["context"]) == ("MASE", "96", "28d")
                    and key in expected):
                require(int(row["n_sensors"]) == support[key[1]] and math.isfinite(float(row["skill"])),
                        "SKILL SUPPORT")
                rows.append(row)
    require(len(rows) == len(expected) and {(r["model"], r["group"]) for r in rows} == expected,
            "INCOMPLETE SKILL GRID")
    return {"hashes": hashes, "runs": selected, "skill": rows, "reference": report["reference"]}


# Extend historical records only for known schema additions. Their archived bytes are pinned separately.
def original(path: Path, model: str, series: dict) -> tuple[dict, dict]:
    run = ROSTER[model]
    hashes = verify_files(path, RUN_FILES, SOURCES[run])
    record = json.loads((path / "run.json").read_bytes())
    days = record["context_days"]
    require(record["run_id"] == run and record["model"] == model and record["code"]["dirty"] is False
            and record["period"] == "test" and record.get("task_set", "october") == "october"
            and record["snapshot"] == SNAPSHOT and record["settings"] == SETTINGS and record["seed"] == 0
            and record.get("trained", False) == (model in TRAINED) and not record.get("pooled", False)
            and record.get("origin_stride", 1) == 1 and 28 in days
            and record.get("validity_context_days", list(tasks.CONTEXT_DAYS)) == list(tasks.validity_context_days(days))
            and record["forecasts_sha256"] == hashes["forecasts.csv.gz"], "HISTORICAL RUN IDENTITY")
    recipe = record.get("covariates") or {}
    require(recipe.get("set", "") == model.partition("+")[2] and not recipe.get("oracle"), "RECIPE IDENTITY")
    sensors = tasks.set_stations("october") if recipe else tasks.TASKS
    require(set(record["counts"]) == set(sensors), "SOURCE ROSTER")
    eligible = calendar(path, record, series)
    fits = {s: record["counts"][s]["fit"] for s in SENSORS} if model in TRAINED else {}
    return {"run": run, "hashes": hashes, "config": record["model_params"], "code": record["code"],
            "contexts": days, "recipe": recipe, "fits": fits,
            "eligible": {s: list(index.strftime(TIME_FORMAT)) for s, index in eligible.items()}}, eligible


# Materialize the complete prospective design before computing model outputs.
def create_lock(paths: dict) -> dict:
    roots = {k: safe(Path(v)) for k, v in paths.items()}
    frames = snapshot(roots["snapshot"])
    series = {s: tasks.target_series(frames[s], task) for s, task in tasks.TASKS.items()}
    records, valid = {}, {}
    for model, run in ROSTER.items():
        records[model], eligible = original(roots["results"] / run, model, series)
        valid.update({(model, s): eligible[s] for s in SENSORS if s in eligible})
    panel = common_panel(valid)
    require(panel_sha(panel) == PANEL_SHA, "PANEL DIGEST")
    common = {s: list(intersection(valid, s).strftime(TIME_FORMAT)) for s in SENSORS}
    require([len(common[s]) for s in SENSORS] == [213, 221], "COMMON SUPPORT")
    inputs, coverage, targets = {}, {}, {}
    for model, sensor in CELLS:
        data = Inputs.from_frames(frames, model, sensor)
        key = cell(model, sensor)
        inputs[key], coverage[key] = {}, {}
        for origin in panel[sensor]:
            stamp = origin.strftime(TIME_FORMAT)
            past, features = data.window(origin)
            identity = input_identity(past, features)
            require(targets.setdefault((sensor, stamp), identity["target"]) == identity["target"], "TARGET DRIFT")
            inputs[key][stamp] = identity
            coverage[key][stamp] = data.coverage(past.index)
    plan = {label: list(schedule(label)) for label in "AB"}
    definitions = {s: asdict(task) for s, task in tasks.TASKS.items()}
    selected = {s: list(index.strftime(TIME_FORMAT)) for s, index in panel.items()}
    return {"schema": 1, "paths": {k: str(v) for k, v in roots.items()}, "snapshot": SNAPSHOT,
            "reports": {role: report_source(roots[role], role) for role in REPORTS},
            "sources": records, "checkpoints": checkpoints(roots["checkpoints"]), "inventory": CHECKPOINT_SHA,
            "settings": SETTINGS, "tasks": definitions, "common": common, "panel": selected, "panel_sha": PANEL_SHA,
            "inputs": inputs, "coverage": coverage, "plan": plan, "seed": 0, "singleton": True, "timesfm_batch": 1,
            "fingerprints": {k: digest(v) for k, v in (("tasks", definitions), ("valid", records), ("plan", plan),
                                                       ("panel", selected), ("inputs", inputs))},
            "forecast": "base64, little-endian float64, C order [1,96,9], unsorted deciles 0.1 to 0.9",
            "runtime": runtime(), "release": release()}


# Verify literal thread declarations, including local model parameters nested under hyperparameters.
def check_threads(config: dict, pools: list) -> None:
    for name, value in config.items():
        if isinstance(value, dict):
            check_threads(value, [])
        if name in ("n_jobs", "torch_threads", "torch_interop", "worker_count", "num_threads"):
            require(value == 1, "THREAD POLICY")
        if name == "device":
            require(value == "cpu", "NON-CPU DEVICE")
    for pool in pools:
        require(pool["num_threads"] == 1, "NATIVE THREAD POLICY")


# Torch initialization is explicit pre-factory work. Do not initialize a GPU even on an MPS host.
def initialize(model: str) -> None:
    require(all(os.environ.get(k) == v for k, v in CONTROLS.items()), "WORKER CONTROLS")
    random.seed(0)
    np.random.seed(0)
    if model != "sf_mstl_arima":
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.manual_seed(0)
        require(not torch.cuda.is_available() and str(torch.get_default_device()) == "cpu", "CPU REQUIRED")


# Check again after lazy imports. Native libraries not exposed by threadpoolctl remain unobserved.
def thread_state(config: dict) -> dict:
    from threadpoolctl import threadpool_info
    pools = [{k: p[k] for k in ("internal_api", "prefix", "num_threads")} for p in threadpool_info()]
    state = {"worker_count": worker_count(), "observable": pools, "unobserved": "pools outside threadpoolctl"}
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        state.update(torch_threads=torch.get_num_threads(), torch_interop=torch.get_num_interop_threads())
    check_threads(state, pools)
    check_threads(config, [])
    return state


# Account for amended metadata, singleton padding and explicit single-thread settings.
def effective_config(model: str, original_config: dict) -> dict:
    spec = json.loads(canonical(original_config))
    for section in (spec, spec.get("hyperparameters", {})):
        for field in ("n_jobs", "torch_threads"):
            if field in section:
                section[field] = 1
    if model == "timesfm25":
        spec["batch_size"] = 1
    if model == "moirai2_small":
        from importlib.metadata import version
        from benchmark.models.moirai_models import NO_DEPS
        spec["no_deps_versions"] = {name: version(name) for name in NO_DEPS}
    if model == "ag_direct_tabular":
        spec.update(tuning_days=0, holdout_steps=0, train_min_past=0)
    return spec


# No trained factory or unrestricted model name can be reached from this dispatch.
def build_adapter(model: str) -> tuple[Callable, dict]:
    require(model in ROSTER and model not in TRAINED, "UNSUPPORTED ADAPTER")
    if model == "timesfm25":
        return models.timesfm25_forecaster(*models.TIMESFM25, batch_size=1)
    if model in models.BASELINES:
        return models.BASELINES[model].build()
    return models.ZERO_SHOT[model.partition("+")[0]].build()


# Materialized order is preserved losslessly. Count crossings before sorting and negatives afterward.
def result(values: np.ndarray, statuses: list, point_only: bool) -> dict:
    if values.shape != (1, 96, 9):
        return {"error": "shape"}
    if not np.isfinite(values).all():
        return {"error": "nonfinite"}
    if not (isinstance(statuses, list) and len(statuses) == 1 and isinstance(statuses[0], str)
            and statuses[0] in ("ok", "fallback")):
        return {"error": "status"}
    if point_only and not (values == values[:, :, :1]).all():
        return {"error": "point"}
    raw = values.astype("<f8", copy=False).tobytes()
    ordered = np.sort(values[0], axis=1)
    return {"forecast_sha": hashlib.sha256(raw).hexdigest(), "deciles": base64.b64encode(raw).decode("ascii"),
            "crossed": int((np.diff(values[0], axis=1) < 0).any(axis=1).sum()),
            "negative_lower": int((ordered[:, 0] < 0).sum()), "negative_median": int((ordered[:, 4] < 0).sum())}


# Include per-origin preprocessing and materialization. Hash and validate after the clock stops.
def call(model: Callable, data: Inputs, origin: pd.Timestamp, point_only: bool,
         clock: Callable = time.perf_counter_ns) -> dict:
    row = {"origin": origin.strftime(TIME_FORMAT), "status": "failed"}
    past = features = None
    start = clock()
    try:
        past, features = data.window(origin)
        kwargs = {} if features is None else {"covariates": [features]}
        values, statuses = model([past], tasks.HORIZON, tasks.QUANTILE_LEVELS, 0, **kwargs)
        values = np.array(values, dtype="<f8", order="C", copy=True)
    except Exception as error:
        row.update(elapsed_ns=clock() - start, error="exception", exception=failure(error))
    else:
        row["elapsed_ns"] = clock() - start
        row.update(result(values, statuses, point_only))
        if "error" not in row:
            row["status"] = statuses[0]
    if past is not None:
        row["inputs"] = input_identity(past, features)
    return row


# One process owns one factory call, one warm-up, then the entire chronological panel.
def measure(load: Callable, data: Inputs, origins: list, point_only: bool, record: Callable,
            clock: Callable = time.perf_counter_ns) -> None:
    start = clock()
    try:
        forecast, config = load()
    except Exception as error:
        record(dict(stage="cold", elapsed_ns=clock() - start, status="failed", exception=failure(error)))
        raise
    record(dict(stage="cold", elapsed_ns=clock() - start, status="ok", config=config))
    for i, origin in enumerate([origins[0], *origins]):
        row = call(forecast, data, origin, point_only, clock)
        record(dict(row, stage="measured" if i else "warm"))


# Read a complete tree without following directory links, hard links, devices or named pipes.
def inventory(folder: Path) -> dict:
    root = safe(folder)
    require(root.is_dir() and root.stat().st_uid == os.getuid(), "UNSAFE PREDICTOR ROOT")
    files = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        require(not path.is_symlink() and path.stat().st_uid == os.getuid()
                and "\n" not in relative and "\r" not in relative, "UNSAFE PREDICTOR ENTRY")
        files[relative] = None if path.is_dir() else sha256_file(regular(path))
    require(any(files.values()), "EMPTY PREDICTOR TREE")
    return files


# Reject additions, mutations, omissions and replaced directories before deserialization.
def verify_tree(folder: Path, expected: dict) -> None:
    require(inventory(folder) == expected, "PREDICTOR TREE CHANGED")


# Preserve the registered default recipe, task exclusions and exclusive pre-test cutoff.
def training_data(model: str, sensor: str, history: pd.Series) -> tuple[list, dict]:
    require(model in TRAINED and sensor in SENSORS, "INVALID TRAINED CELL")
    task = tasks.TASKS[sensor]
    cutoff = pd.Timestamp(task.test_start)
    items = tasks.training_items(history, task, cutoff)
    require(items and all(i.index.max() < cutoff for i in items), "TRAINING CUTOFF")
    return items, models.TRAINED[model].build()[1]


# Keep AutoGluon out of the controller and out of synthetic tests.
def load_predictor(path: Path, require_version_match: bool):
    from autogluon.timeseries import TimeSeriesPredictor
    return TimeSeriesPredictor.load(str(path), require_version_match=require_version_match)


# Match the registered values-only forecaster, with explicit version and cache checks.
def restored(path: Path) -> Callable:
    predictor = load_predictor(path, require_version_match=True)

    # A singleton must return exactly the requested item's next 96 timestamps.
    def forecast(contexts: list, horizon: int, levels: tuple, seed: int) -> tuple:
        require(len(contexts) == 1 and horizon == 96 and levels == tasks.QUANTILE_LEVELS, "PREDICTOR REQUEST")
        prediction = predictor.predict(_batch_frame(contexts), random_seed=seed, use_cache=False)
        index = pd.date_range(contexts[0].index[-1] + tasks.STEP, periods=horizon, freq=tasks.STEP)
        require(prediction.index.equals(pd.MultiIndex.from_product([["000000"], index])), "PREDICTION GRID")
        return _quantiles(prediction, 1, levels, False), ["ok"]

    return forecast


# Both fresh-process predictions must exactly reproduce the original singleton.
def check_restoration(live: dict, attempts: list) -> None:
    keys = ("origin", "inputs", "forecast_sha", "deciles")
    require(len(attempts) == 2 and live["status"] == "ok" and
            all(r["status"] == "ok" and all(r[k] == live[k] for k in keys) for r in attempts), "RESTORATION FAILED")


# Fit once in a dedicated process and copy before the trainer's TemporaryDirectory goes out of scope.
def fit_predictor(model: str, sensor: str, data: Inputs, origin: pd.Timestamp, source: dict, folder: Path) -> dict:
    items, spec = training_data(model, sensor, data.target)
    prior = source["fits"][sensor]
    window = {"cutoff": pd.Timestamp(tasks.TASKS[sensor].test_start).strftime(TIME_FORMAT),
              "items": len(items), "steps": sum(map(len, items)), "first": items[0].index[0].strftime(TIME_FORMAT),
              "last": items[-1].index[-1].strftime(TIME_FORMAT)}
    require(all(prior[k] == v for k, v in window.items()), "HISTORICAL TRAINING SUPPORT")
    trainer, actual = models.TRAINED[model].build()
    require(canonical(spec) == canonical(actual) == canonical(effective_config(model, source["config"])),
            "HISTORICAL TRAINING RECIPE")
    start = time.perf_counter_ns()
    forecast, info = trainer(sensor, items, 0)
    elapsed = time.perf_counter_ns() - start
    require(all(prior[k] == info[k] for k in ("models", "training_rows", "tuning_days", "holdout_steps", "tuning_end")
                if k in prior), "TRAINING RECEIPT")
    original_tree = Path(forecast.workdir.name) / "predictor"
    reference = call(forecast, data, origin, False)
    require(reference["status"] == "ok", "LIVE PREDICTION FAILED")
    before = inventory(original_tree)
    shutil.copytree(original_tree, folder, symlinks=True)
    verify_tree(folder, before)
    return {"support": window, "fit": info, "config": spec, "fit_ns": elapsed, "device": "cpu",
            "threads": thread_state(spec), "live": reference, "tree": before, "tree_sha": digest(before)}


# Linear interpolation at 9(n-1)/10, retaining the exact rank even at integer boundaries.
def percentiles(values: list) -> tuple:
    ordered = sorted(values)
    i, remainder = divmod(9 * (len(ordered) - 1), 10)
    p90 = (ordered[i] * (10 - remainder) + ordered[min(i + 1, len(ordered) - 1)] * remainder) / 10
    return median(ordered), p90


# Cold and first-call observations are never pooled with steady-state inference.
def summary(groups: list, cold: list, warm: list, peaks: list) -> dict:
    require(len(groups) == len(cold) == len(warm) == len(peaks) == 3, "REPEAT COUNT")
    pooled = [elapsed for group in groups for elapsed in group]
    typical, p90 = percentiles(pooled)
    medians, tails = zip(*(percentiles(group) for group in groups))
    spread = max(medians) - min(medians)
    middle = median(medians)
    return {"count": len(pooled), "median_ns": typical, "p90_ns": p90, "repeat_medians_ns": list(medians),
            "repeat_p90_ns": list(tails), "min_median_ns": min(medians), "max_median_ns": max(medians),
            "spread_ns": spread, "relative_spread": spread / middle if middle > 0 else None,
            "cold_ns": cold, "first_ns": warm, "peak_bytes": peaks, "peak_mib": max(peaks) / MIB}


# The first attempt is always A. Both sessions use identical inputs, software and predictor trees.
def validate_pair(a: dict, b: dict) -> None:
    require((a["label"], b["label"]) == ("A", "B") and a["run_id"] != b["run_id"], "SESSION IDENTITY")
    require(all(a[k] == b[k] for k in ("lock", "predictors", "environment")), "SESSION MISMATCH")


# Recompute the unsorted digest and all reported diagnostics from the lossless field.
def validate_output(row: dict, point_only: bool) -> None:
    if row["status"] == "failed":
        require(row.get("error") in ("exception", "shape", "nonfinite", "status", "point")
                and "deciles" not in row and "forecast_sha" not in row, "FAILURE RECORD")
        return
    require(row["status"] in ("ok", "fallback"), "FORECAST STATUS")
    raw = base64.b64decode(row["deciles"], validate=True)
    require(len(raw) == 96 * 9 * 8, "FORECAST SIZE")
    expected = result(np.frombuffer(raw, dtype="<f8").reshape(1, 96, 9), [row["status"]], point_only)
    require("error" not in row and "error" not in expected and all(row[k] == v for k, v in expected.items()),
            "FORECAST DIGEST")


# Read the exact expected sequence once. A duplicate cannot stand in for a missing key.
def parse_rows(rows: list, label: str, lock: dict) -> dict:
    width = PANEL_SIZE + 2
    jobs = list(schedule(label))
    require(len(rows) == width * len(jobs), "INCOMPLETE GRID")
    workers, groups = set(), {cell(m, s): [] for m, s in CELLS}
    for pos, (repeat, model, sensor) in enumerate(jobs):
        group = rows[pos * width:(pos + 1) * width]
        cold = group[0]
        key = cell(model, sensor)
        require(cold["status"] == "ok" and cold["stage"] == "cold" and cold["worker"] not in workers,
                "WORKER REUSE OR LOAD FAILURE")
        workers.add(cold["worker"])
        origins = lock["panel"][sensor]
        require(len(origins) == PANEL_SIZE and sorted(set(origins)) == origins, "PANEL ORDER")
        previous = 0
        for i, row in enumerate(group):
            require((row["model"], row["sensor"], row["repeat"]) == (model, sensor, repeat)
                    and row["worker"] == cold["worker"] and row["pid"] == cold["pid"] and row["pid"] > 0,
                    "WORKER GRID")
            require(type(row["elapsed_ns"]) is int and row["elapsed_ns"] >= 0
                    and type(row["rss_bytes"]) is int and row["rss_bytes"] >= previous and row["rss_bytes"] > 0,
                    "INVALID OBSERVATION")
            previous = row["rss_bytes"]
            if not i:
                continue
            origin = origins[max(i - 2, 0)]
            require(row["stage"] == ("warm" if i == 1 else "measured") and row["origin"] == origin, "ORIGIN GRID")
            if row["status"] != "failed" or "inputs" in row:
                require(row["inputs"] == lock["inputs"][key][origin], "INPUT DRIFT")
            validate_output(row, model == "ag_savg672")
        groups[key].append(group)
    return groups


# Preserve failure durations without presenting a partial sample as a latency estimate.
def summarize_cell(groups: list) -> dict:
    calls = [r for g in groups for r in g[1:]]
    measured = [r for r in calls if r["stage"] == "measured"]
    bad = [r for r in calls if r["status"] != "ok"]
    info = {"statuses": dict(Counter(r["status"] for r in measured)),
            "issues": [{k: row.get(k) for k in ("repeat", "stage", "origin", "elapsed_ns", "status", "error",
                                                "exception")} for row in bad],
            "diagnostics": {k: sum(row.get(k, 0) for row in measured)
                            for k in ("crossed", "negative_lower", "negative_median")},
            "count": sum(r["status"] == "ok" for r in measured)}
    if not bad:
        info.update(summary([[r["elapsed_ns"] for r in g[2:]] for g in groups],
                            [g[0]["elapsed_ns"] for g in groups], [g[1]["elapsed_ns"] for g in groups],
                            [g[-1]["rss_bytes"] for g in groups]))
    return info


# Check the first-call duplicate, all repeated origins, and every configuration across the pair.
def compare_runs(first: tuple, second: tuple, lock: dict) -> dict:
    a, left = first
    b, right = second
    validate_pair(a, b)
    require({r["worker"] for r in left}.isdisjoint(r["worker"] for r in right), "SHARED WORKER")
    parsed = [parse_rows(left, "A", lock), parse_rows(right, "B", lock)]
    reports = {}
    for model, sensor in CELLS:
        key = cell(model, sensor)
        groups = [part[key] for part in parsed]
        sessions = [summarize_cell(g) for g in groups]
        all_groups = groups[0] + groups[1]
        configs = {digest(group[0].get("config")) for group in all_groups}
        require(len(configs) == 1, "CONFIGURATION DRIFT")
        by_origin = {}
        for group in all_groups:
            for row in group[1:]:
                by_origin.setdefault(row["origin"], set()).add((row["status"], row.get("forecast_sha")))
        changed = sorted(origin for origin, hashes in by_origin.items() if len(hashes) != 1)
        x, y = (s.get("median_ns", 0) for s in sessions)
        difference = abs(y - x) / x if x > 0 and y > 0 else None
        reasons = []
        if any(s["issues"] for s in sessions):
            reasons.append("unsuccessful calls")
        if changed:
            reasons.append("forecast mismatch")
        if not stable(x, y):
            reasons.append("invalid or unstable medians")
        reports[key] = {"A": sessions[0], "B": sessions[1], "difference": difference, "changed": changed,
                        "quotable": not reasons, "reasons": reasons, "config_sha": configs.pop()}
    return reports


# JSON within CSV cells is restricted to the nested records. Plain columns remain directly inspectable.
FIELDS = ("model", "sensor", "repeat", "stage", "origin", "pid", "worker", "utc", "elapsed_ns", "rss_bytes",
          "status", "error", "exception", "crossed", "negative_lower", "negative_median", "inputs", "config",
          "forecast_sha", "deciles")
NUMBERS = {"repeat", "pid", "elapsed_ns", "rss_bytes", "crossed", "negative_lower", "negative_median"}


# Refuse truncated rows, schema drift and surplus fields, even if a producer updates its digest.
def read_csv(path: Path) -> list:
    rows = []
    with regular(path).open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file, strict=True)
        require(tuple(reader.fieldnames) == FIELDS, "CSV HEADER")
        for raw in reader:
            require(None not in raw and None not in raw.values(), "CSV WIDTH")
            rows.append({k: int(v) if k in NUMBERS else json.loads(v) if k in ("inputs", "config") else v
                         for k, v in raw.items() if v != ""})
    return rows


# A completion line authenticates the preceding condition bytes and the final CSV.
class Journal:
    # Construct paths without touching an existing run.
    def __init__(self, path: Path, header: dict):
        self.path, self.header = path, header
        self.count, self.closed = 0, False
        self.csv_path = path / "timings.csv"
        self.log_path = path / "conditions.txt"

    # Use exclusive creation for both files, including within a fresh destination.
    def __enter__(self) -> "Journal":
        self.log = self.log_path.open("xb")
        try:
            self.data = self.csv_path.open("x", encoding="utf-8", newline="")
        except BaseException:
            self.log.close()
            raise
        self.writer = csv.DictWriter(self.data, fieldnames=FIELDS, lineterminator="\n")
        self.writer.writeheader()
        self.event("start", header=self.header)
        return self

    # Condition records are newline-delimited canonical JSON.
    def event(self, kind: str, **fields) -> None:
        require(not self.closed, "SEALED RUN")
        self.log.write((canonical(dict(kind=kind, utc=utc(), **fields)) + "\n").encode())
        self.log.flush()

    # Each attempted call is durable independently of subsequent worker success.
    def record(self, row: dict) -> None:
        require(not self.closed, "SEALED RUN")
        self.writer.writerow({k: canonical(v) if k in ("inputs", "config") else v for k, v in row.items()})
        self.count += 1
        self.data.flush()

    # The controller validates the actual CSV against the locked grid before sealing.
    def finish(self) -> None:
        self.data.flush()
        os.fsync(self.data.fileno())
        self.event("complete", rows=self.count, csv_sha=sha256_file(self.csv_path),
                   conditions_sha=sha256_file(self.log_path))
        os.fsync(self.log.fileno())
        self.closed = True

    # Always leave the evidence in place. Never attach completion to an interrupted attempt.
    def __exit__(self, kind, value, trace) -> None:
        try:
            if not self.closed:
                self.event("incomplete", rows=self.count, error=failure(value) if kind else "unfinished")
        finally:
            self.data.close()
            self.log.close()


# Reopen immutable evidence. Completion must be the last record, with exactly the two expected files.
def read_run(path: Path) -> tuple[dict, list]:
    path = safe(path)
    require({p.name for p in path.iterdir()} == {"conditions.txt", "timings.csv"}, "RUN CONTENTS")
    require(footprint(path) < 256 * MIB, "RUN READBACK BUDGET")
    raw = regular(path / "conditions.txt").read_bytes()
    lines = raw.splitlines(keepends=True)
    require(len(lines) >= 2 and raw.endswith(b"\n"), "INCOMPLETE LOG")
    end = json.loads(lines[-1])
    require(end["kind"] == "complete", "INCOMPLETE RUN")
    require(hashlib.sha256(b"".join(lines[:-1])).hexdigest() == end["conditions_sha"]
            and sha256_file(regular(path / "timings.csv")) == end["csv_sha"], "RUN DIGEST")
    events = [json.loads(line) for line in lines[:-1]]
    require(events[0]["kind"] == "start" and all(e["kind"] not in {"start", "incomplete", "complete"}
                                               for e in events[1:]), "RUN LIFECYCLE")
    rows = read_csv(path / "timings.csv")
    require(end["rows"] == len(rows), "INCOMPLETE CSV")
    return dict(events[0]["header"], events=events[1:], start=events[0]["utc"], end=end["utc"],
                hashes={"timings.csv": end["csv_sha"], "conditions.txt": hashlib.sha256(raw).hexdigest()}), rows


# Seal all non-directory content except the checksum list itself. Predictor inventories also bind directories.
def checksums(path: Path) -> str:
    return "".join(f"{sha}  {name}\n" for name, sha in inventory(path).items()
                   if name != "SHA256SUMS" and sha is not None)


# New files only. Keep even a failed attempt recognizable by the absence of a seal.
def save_json(path: Path, content: dict) -> str:
    with path.open("x", encoding="utf-8") as file:
        file.write(canonical(content) + "\n")
        file.flush()
        os.fsync(file.fileno())
    return sha256_file(path)


# Only the separately retained manifest digest is a trust anchor.
def seal(path: Path, content: dict) -> str:
    anchor = save_json(path / "manifest.json", content)
    with (path / "SHA256SUMS").open("x", encoding="utf-8") as file:
        file.write(checksums(path))
    require(open_manifest(path, anchor, content["role"]) == json.loads(canonical(content)), "SEAL READBACK")
    return anchor


# Read, authenticate and parse the same bytes. An internally consistent replacement tree is insufficient.
def trusted_json(path: Path, expected: str) -> dict:
    data = regular(path).read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, "EXTERNAL DIGEST MISMATCH")
    return json.loads(data)


# Serialized model folders are private, non-relocatable and specific to the prepared input lock.
def open_manifest(path: Path, expected: str, role: str) -> dict:
    path = safe(path)
    require(path.is_dir() and path.stat().st_uid == os.getuid() and path.stat().st_mode & 0o077 == 0,
            "UNSAFE MANIFEST DIRECTORY")
    manifest = trusted_json(path / "manifest.json", expected)
    require(manifest["role"] == role and manifest["location"] == str(path), "MANIFEST IDENTITY")
    if role in ("lock", "comparison"):
        require({p.name for p in path.iterdir()} == {"manifest.json", "SHA256SUMS"}, "UNEXPECTED CONTENTS")
    require(regular(path / "SHA256SUMS").read_text() == checksums(path), "CONTENT DIGEST")
    return manifest


# Evaluate the second sample and retain the original two. Require a complete numeric process table.
def check_cpu(text: str, owned: set, previous: float = 0) -> float:
    samples = re.split(r"(?m)^Processes:", text)
    require(len(samples) == 3, "MISSING CPU SAMPLE")
    parts = re.split(r"(?m)^\s*PID\s+COMMAND\s+%CPU[ \t]*$", samples[-1])
    require(len(parts) == 2 and parts[1].strip(), "MISSING CPU TABLE")
    total = 0.0
    for line in parts[1].strip().splitlines():
        pid, details = line.split(maxsplit=1)
        name, cpu = details.rsplit(maxsplit=1)
        percent = float(cpu.rstrip("%"))
        require(name and math.isfinite(percent) and percent >= 0, "INVALID CPU SAMPLE")
        if int(pid) not in owned:
            require(percent < 80, "COMPETING PROCESS")
            total += percent
    require(not (total >= 90 and previous >= 90), "SUSTAINED COMPETING LOAD")
    return total


# AC power alone does not establish that the external source can support the machine.
def check_machine(power: str, connected: bool, pressure: int, free: int) -> None:
    require("AC Power" in power and connected and pressure == 1 and free >= 10 * 2**30, "MACHINE CONDITIONS")


# Include controller time and temporary worker output. Neither limit may be extended in flight.
def check_budget(elapsed: float, size: int, seconds: int, limit: int) -> None:
    require(0 <= elapsed < seconds and 0 <= size < limit, "BUDGET EXHAUSTED")


# Allow one second of scheduling jitter plus a blocking two-sample top call.
def check_gap(seconds: float) -> None:
    require(0 <= seconds <= 7, "MONITOR GAP")


# Record a lower bound on simultaneous RSS but never promote a process pool to a controlled timing.
def check_children(children: list) -> None:
    require(not children, "PARALLEL CHILDREN")


# Only grow beneath the designated output and scratch directories.
def footprint(*folders: Path) -> int:
    total = 0
    for folder in folders:
        for path in folder.rglob("*"):
            try:
                total += path.lstat().st_size
            except FileNotFoundError:
                continue  # the worker may already have removed a temporary file
    return total


# Keep the sampled descendants separate from the worker's own OS lifetime maximum.
def memory(pid: int | None) -> dict:
    import psutil
    controller = psutil.Process()
    state = {"controller_rss": controller.memory_info().rss, "children": [], "worker_rss": 0}
    if pid is not None:
        try:
            process = psutil.Process(pid)
            state["worker_rss"] = process.memory_info().rss
            for child in process.children(recursive=True):
                state["children"].append({"pid": child.pid, "rss": child.memory_info().rss})
        except psutil.NoSuchProcess:
            pass  # the controller also verifies the exit code and process group
    state["sampled_tree_rss"] = state["worker_rss"] + sum(p["rss"] for p in state["children"])
    return state


# Keep command output for audit, including both top samples. Filter battery data at collection.
def conditions(folder: Path, cpu: bool, initial: bool) -> dict:
    if initial:
        facts = {"date": command("/bin/date", "-u"), "os": command("/usr/bin/sw_vers"),
                 "arch": command("/usr/bin/uname", "-m"),
                 "hardware": command("/usr/sbin/sysctl", "hw.ncpu", "hw.memsize", "machdep.cpu.brand_string")}
    else:
        facts = {}
    if cpu:
        facts["top"] = command("/usr/bin/top", "-l", "2", "-o", "cpu", "-n", "5", "-stats", "pid,command,cpu")
    battery = command("/usr/sbin/ioreg", "-r", "-c", "AppleSmartBattery")
    fields = re.findall(r'"(?:ExternalConnected|ExternalChargeCapable|IsCharging)" = (?:Yes|No)', battery)
    return {**facts, "power": command("/usr/bin/pmset", "-g", "batt"), "external": fields,
            "pressure": command("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"),
            "swap": command("/usr/sbin/sysctl", "vm.swapusage"), "df": command("/bin/df", "-h", str(folder)),
            "free": shutil.disk_usage(folder).free}


# Evaluate the recorded readings, both live and at comparison.
def validate_sample(sample: dict, previous: float) -> float:
    connected = all(f'"{key}" = Yes' in sample["external"] for key in ("ExternalConnected", "ExternalChargeCapable"))
    check_machine(sample["power"], connected, int(sample["pressure"]), sample["free"])
    check_children(sample["children"])
    if "hardware" in sample:
        require(sample["arch"] == "arm64" and "Apple M3 Pro" in sample["hardware"]
                and str(18 * 2**30) in sample["hardware"], "UNEXPECTED HARDWARE")
    if "top" in sample:
        return check_cpu(sample["top"], {sample["controller"], sample["pid"]}, previous)
    return previous


# Run health checks from the controller, including while a worker has not produced any output.
class Monitor:
    # Every active worker belongs to a fresh session. The monitor never starts a second model.
    def __init__(self, path: Path, scratch: Path, args: argparse.Namespace, event: Callable, start: float):
        self.path, self.scratch, self.event = path, scratch, event
        self.seconds, self.limit = args.max_seconds, args.max_mib * MIB
        self.start, self.last, self.last_cpu = start, None, None
        self.competing, self.size = 0.0, 0

    # A monotonic deadline remains active during startup, quiet periods and worker cleanup.
    def tick(self, pid: int | None = None, *, force: bool = False, cpu: bool = False) -> None:
        now = time.monotonic()
        check_budget(now - self.start, self.size, self.seconds, self.limit)
        if self.last is not None:
            check_gap(now - self.last)
        cpu = cpu or self.last_cpu is None or now - self.last_cpu >= 60
        if not (cpu or force) and self.last is not None and now - self.last < 5:
            return
        facts = conditions(self.path, cpu, self.last is None)
        self.size = footprint(self.path, self.scratch)
        sample = dict(facts, **memory(pid), controller=os.getpid(), pid=pid, size=self.size,
                      elapsed=now - self.start, overhead=time.monotonic() - now)
        self.event("sample", sample=sample)
        self.competing = validate_sample(sample, self.competing)
        check_gap(time.monotonic() - now)
        check_budget(time.monotonic() - self.start, self.size, self.seconds, self.limit)
        self.last = now
        if cpu:
            self.last_cpu = now

    # Lightning imports Matplotlib. On macOS a cold font scan can start system_profiler descendants.
    # Complete discovery in an isolated setup session, never inside a model worker or its timers.
    def prepare_fonts(self) -> None:
        cache = safe(self.scratch / "mpl")
        cache.mkdir(mode=0o700)
        process = subprocess.Popen([str(BENCH), "-IB", "-c", "import matplotlib.font_manager"],
                                   cwd=ROOT, env=worker_environment(self.scratch), start_new_session=True,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            while process.poll() is None:
                self.tick()
                time.sleep(0.1)
        finally:
            stop_worker(process)
        files = list(cache.glob("fontlist-v*.json"))
        require(process.returncode == 0 and len(files) == 1 and regular(files[0]).stat().st_size > 0,
                "FONT CACHE SETUP")

    # Charge setup to the command budget, then require a full idle minute before the first worker.
    def preflight(self) -> None:
        self.tick(cpu=True)
        start = time.monotonic_ns()
        self.prepare_fonts()
        self.event("font_cache", elapsed_ns=time.monotonic_ns() - start)
        self.tick(cpu=True)
        end = self.last + 60
        while time.monotonic() < end:
            time.sleep(min(0.25, max(0, end - time.monotonic())))
            if time.monotonic() < end:
                self.tick()
        self.tick(cpu=True)


# Use a private stdout channel for JSON and discard arbitrary library output.
def worker_command(model: str, sensor: str) -> list:
    code = ("import os; channel=os.dup(1); os.dup2(2,1); "
            "from scripts.time_models import worker; worker(channel)")
    return [str(interpreter(model, sensor)), "-sB", "-c", code]


# Verify that a freshly created session did not leave any running descendants.
def group_gone(pid: int) -> None:
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return
    raise GuardError("WORKER GROUP STILL ACTIVE")


# Interrupt only the group created by this controller, then reap it and verify cleanup.
def stop_worker(process: subprocess.Popen) -> None:
    if process.poll() is None:
        try:
            require(os.getpgid(process.pid) == process.pid, "UNOWNED PROCESS GROUP")
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            require(os.getpgid(process.pid) == process.pid, "UNOWNED PROCESS GROUP")
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
    group_gone(process.pid)


# Verify inputs from a controller-selected manifest. The child never accepts an arbitrary origin list.
def locked(path: Path, expected: str) -> dict:
    lock = open_manifest(path, expected, "lock")
    require(lock["schema"] == 1 and lock["snapshot"] == SNAPSHOT and lock["settings"] == SETTINGS
            and lock["panel_sha"] == PANEL_SHA and lock["seed"] == 0 and lock["timesfm_batch"] == 1
            and lock["singleton"] is True and lock["inventory"] == CHECKPOINT_SHA, "LOCK SETTINGS")
    panel = {s: pd.DatetimeIndex(lock["panel"][s]) for s in SENSORS}
    require(panel_sha(panel) == PANEL_SHA and all(len(p) == PANEL_SIZE for p in panel.values()), "LOCK PANEL")
    require(all(lock["plan"][label] == [list(job) for job in schedule(label)] for label in "AB"), "LOCK ORDER")
    for model, run in ROSTER.items():
        source = lock["sources"][model]
        require(source["run"] == run and digest(source["hashes"]) == SOURCES[run], "SOURCE IDENTITY")
    for k in ("plan", "inputs", "panel", "tasks"):
        require(digest(lock[k]) == lock["fingerprints"][k], "LOCK FINGERPRINT")
    require(lock["release"] == release(), "RELEASE DRIFT")
    return lock


# Authenticate the whole handoff in the controller, then recheck the selected tree in the loading child.
def prepared(path: Path, expected: str, lock_sha: str, lock: dict) -> dict:
    receipt = open_manifest(path, expected, "predictors")
    require(receipt["lock"] == lock_sha and receipt["release"] == lock["release"]
            and receipt["runtime"] == lock["runtime"], "PREDICTOR PROVENANCE")
    require(sha256_file(regular(path / "conditions.txt")) == receipt["trace_sha"], "PREPARATION TRACE")
    keys = {cell(m, s) for m in TRAINED for s in SENSORS}
    require(set(receipt["cells"]) == keys, "TRAINED ROSTER")
    expected_names = keys | {f"{key}.json" for key in keys} | {"manifest.json", "SHA256SUMS", "conditions.txt"}
    require({p.name for p in path.iterdir()} == expected_names, "PREDICTOR DIRECTORY CONTENTS")
    for key in keys:
        item = receipt["cells"][key]
        fit = trusted_json(path / f"{key}.json", item["fit_sha"])
        require(fit["lock"] == lock_sha and fit["cell"] == key and fit["worker"] != item["worker"]
                and digest(fit["tree"]) == fit["tree_sha"], "FIT IDENTITY")
        check_restoration(fit["live"], item["restored"])
        verify_tree(path / key, fit["tree"])
    return receipt


# Only locally created, authenticated trees can reach the public pickle loader.
def tree_for_job(job: dict, key: str, lock: dict) -> tuple[Path, dict]:
    directory = safe(Path(job["predictors"]))
    if job["mode"] == "restore":
        require(directory == Path(job["output"]), "RESTORATION DIRECTORY")
        anchor = job["fit_sha"]
    else:
        manifest = trusted_json(directory / "manifest.json", job["predictors_sha"])
        require(manifest["role"] == "predictors" and manifest["location"] == str(directory)
                and manifest["lock"] == job["lock_sha"] and manifest["release"] == lock["release"]
                and manifest["runtime"] == lock["runtime"], "PREDICTOR IDENTITY")
        anchor = manifest["cells"][key]["fit_sha"]
    fit = trusted_json(directory / f"{key}.json", anchor)
    require(fit["cell"] == key and fit["lock"] == job["lock_sha"] and fit["tree_sha"] == digest(fit["tree"]),
            "PREDICTOR RECEIPT")
    path = directory / key
    verify_tree(path, fit["tree"])
    return path, fit


# Run one fixed job, with no controller callbacks or model state shared across processes.
def execute_job(job: dict, send: Callable) -> None:
    model, sensor, mode = job["model"], job["sensor"], job["mode"]
    key = cell(model, sensor)
    require(Path(sys.executable) == interpreter(model, sensor) and sys.platform == "darwin", "WORKER INTERPRETER")
    require(mode in ("fit", "restore", "measure"), "JOB MODE")
    lock = locked(Path(job["lock"]), job["lock_sha"])
    if mode == "measure":
        require([job["repeat"], model, sensor] in lock["plan"][job["label"]], "JOB ORDER")
    else:
        require(model in TRAINED, "PREPARATION ROSTER")
    initialize(model)
    data = Inputs.from_frames(snapshot(Path(lock["paths"]["snapshot"])), model, sensor)
    origins = [pd.Timestamp(stamp) for stamp in lock["panel"][sensor]]
    source = lock["sources"][model]
    expected = effective_config(model, source["config"])
    base = model.partition("+")[0]
    if base in models.ZERO_SHOT:
        check_cache(base, lock["checkpoints"][base])
    if model in TRAINED and mode != "fit":
        folder, fit = tree_for_job(job, key, lock)
        require(fit["config"] == expected, "PREDICTOR CONFIGURATION")
    import psutil
    send("ready", threads=thread_state({}), baseline_rss_bytes=psutil.Process().memory_info().rss,
         rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         imports=sorted({name.partition(".")[0] for name in sys.modules}), seed_used=model.startswith("ag_"),
         executable=str(sys.executable))
    if mode == "fit":
        target = safe(Path(job["output"])) / key
        fit = fit_predictor(model, sensor, data, origins[0], source, target)
        require(fit["live"]["inputs"] == lock["inputs"][key][lock["panel"][sensor][0]], "LIVE INPUT DRIFT")
        send("fit", receipt=fit)
        return
    if mode == "restore":
        forecast = restored(folder)
        attempts = [call(forecast, data, origins[0], False) for _ in range(2)]
        send("restore", attempts=attempts, threads=thread_state(expected))
        check_restoration(fit["live"], attempts)
        verify_tree(folder, fit["tree"])
        return

    # Only the strict load or registry factory occurs inside the cold-load interval.
    def load() -> tuple:
        if model in TRAINED:
            return restored(folder), expected
        return build_adapter(model)

    # Publish elapsed times before any late guard can terminate this attempt.
    def record(row: dict) -> None:
        row.update(model=model, sensor=sensor, repeat=job["repeat"], worker=job["worker"], pid=os.getpid(),
                   utc=utc(), rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        send("row", row=row)
        if row["stage"] == "cold":
            if row["status"] == "failed":
                return  # No configuration to check. Let measure re-raise the load error.
            require(row.get("config") == expected, "MODEL CONFIGURATION DRIFT")
        elif row["status"] != "failed":
            require(row["inputs"] == lock["inputs"][key][row["origin"]], "INPUT DRIFT")
            if model in TRAINED and row["stage"] == "warm":
                require(row["status"] == "ok" and row["forecast_sha"] == fit["live"]["forecast_sha"],
                        "PREPARED REFERENCE DRIFT")
        if row["stage"] in ("cold", "warm") or row.get("origin") == lock["panel"][sensor][-1]:
            send("threads", stage=row["stage"], threads=thread_state(expected))

    measure(load, data, origins, model == "ag_savg672", record)
    if model in TRAINED:
        verify_tree(folder, fit["tree"])


# Internal stdin protocol. Redirected stdout/stderr cannot inject exception text or library messages.
def worker(channel: int) -> None:
    with os.fdopen(channel, "w", encoding="utf-8") as out:
        # Keep each message self-contained, including the final success marker.
        def send(kind: str, **fields) -> None:
            print(canonical(dict(kind=kind, **fields)), file=out, flush=True)

        try:
            job = json.loads(sys.stdin.buffer.readline())
            execute_job(job, send)
            send("done")
        except BaseException as error:
            send("error", exception=failure(error))
            raise SystemExit(1) from None


# Multiplex the worker pipe and controller checks, including during a hung import or prediction.
def messages(process: subprocess.Popen, monitor: Monitor) -> Iterator[dict]:
    pending = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        while True:
            monitor.tick(process.pid)
            if not selector.select(timeout=0.25):
                continue
            block = os.read(process.stdout.fileno(), 65536)
            if not block:
                break
            pending.extend(block)
            require(len(pending) < 16 * MIB, "WORKER MESSAGE LIMIT")
            while b"\n" in pending:
                line, _, pending = pending.partition(b"\n")
                yield json.loads(line)
    require(not pending, "INCOMPLETE WORKER MESSAGE")
    while process.poll() is None:
        monitor.tick(process.pid)
        time.sleep(0.05)


# Serialize workers. Verify the protocol, child identity and cleanup before advancing to the next cell.
def launch(job: dict, monitor: Monitor, journal: Journal | None = None) -> dict:
    monitor.tick(force=True)
    job = dict(job, worker=uuid.uuid4().hex)
    model, sensor = job["model"], job["sensor"]
    env = worker_environment(monitor.scratch)
    start = time.monotonic_ns()
    process = subprocess.Popen(worker_command(model, sensor), cwd=ROOT, env=env, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, start_new_session=True)
    identity = {"worker": job["worker"], "pid": process.pid, "cell": cell(model, sensor),
                "mode": job["mode"], "repeat": job.get("repeat")}
    answer = {"worker": job["worker"], "pid": process.pid}
    progress = []
    try:
        monitor.event("launch", **identity)
        process.stdin.write((canonical(job) + "\n").encode())
        process.stdin.close()
        for message in messages(process, monitor):
            kind = message.pop("kind")
            progress.append(kind)
            if kind == "row":
                row = message["row"]
                require(journal is not None and row["worker"] == job["worker"] and row["pid"] == process.pid
                        and row["model"] == model and row["sensor"] == sensor, "WORKER IDENTITY")
                journal.record(row)
            else:
                if kind == "ready":
                    message["startup_ns"] = time.monotonic_ns() - start
                if kind in ("fit", "restore"):
                    answer.update(message)
                monitor.event(kind, **identity, **message)
        expected = ["ready", "row", "threads", "row", "threads"] + ["row"] * PANEL_SIZE + ["threads", "done"]
        if job["mode"] != "measure":
            expected = ["ready", job["mode"], "done"]
        require(process.returncode == 0 and progress == expected, "WORKER EXIT OR PROTOCOL")
    finally:
        try:
            stop_worker(process)
        finally:
            process.stdin.close()
            process.stdout.close()
            monitor.event("exit", **identity, code=process.poll(), elapsed_ns=time.monotonic_ns() - start)
    monitor.tick(force=True)
    return answer


# Verify saved conditions as part of readback, including periods with no worker output.
def audit_events(events: list, rows: list, header: dict, lock: dict) -> None:
    samples = [e["sample"] for e in events if e["kind"] == "sample"]
    require(samples and events[0]["kind"] == events[-1]["kind"] == "sample", "MISSING MONITOR")
    previous, competing, last_top = None, 0.0, None
    for sample in samples:
        elapsed = sample["elapsed"]
        if previous is not None:
            check_gap(elapsed - previous)
        previous = elapsed
        check_gap(sample["overhead"])
        check_budget(elapsed, sample["size"], header["seconds"], header["limit"])
        competing = validate_sample(sample, competing)
        if last_top is not None:
            require(elapsed - last_top <= 62, "MISSING LOAD SAMPLE")
        if "top" in sample:
            last_top = elapsed
    require("hardware" in samples[0] and "top" in samples[0], "NO INITIAL CONDITIONS")
    worker_events = []
    before = []
    fonts_ready = False
    for event in events:
        if event["kind"] == "font_cache":
            require(not fonts_ready and not worker_events and event["elapsed_ns"] > 0, "FONT CACHE SETUP")
            fonts_ready = True
        elif event["kind"] == "sample":
            if fonts_ready and not worker_events and "top" in event["sample"]:
                before.append(event["sample"]["elapsed"])
        else:
            worker_events.append(event)
    require(fonts_ready, "MISSING FONT CACHE SETUP")
    require(len(before) >= 2 and before[-1] - before[0] >= 60, "NO IDLE WINDOW")
    sequence = ["launch", "ready", "threads", "threads", "threads", "done", "exit"]
    jobs = list(schedule(header["label"]))
    require(len(worker_events) == len(jobs) * len(sequence), "WORKER EVENT COUNT")
    for pos, (repeat, model, sensor) in enumerate(jobs):
        group = worker_events[pos * len(sequence):(pos + 1) * len(sequence)]
        cold = rows[pos * (PANEL_SIZE + 2)]
        require([e["kind"] for e in group] == sequence and group[-1]["code"] == 0
                and all((e["worker"], e["pid"], e["repeat"], e["cell"], e["mode"]) ==
                        (cold["worker"], cold["pid"], repeat, cell(model, sensor), "measure") for e in group),
                "WORKER LIFECYCLE")
        ready = group[1]
        require(ready["executable"] == str(interpreter(model, sensor)) and ready["startup_ns"] > 0
                and ready["baseline_rss_bytes"] > 0 and 0 < ready["rss_bytes"] <= cold["rss_bytes"], "WORKER STARTUP")
        require([e["stage"] for e in group[2:5]] == ["cold", "warm", "measured"], "THREAD SAMPLING")
        for event in group[1:5]:
            state = event["threads"]
            require(state["worker_count"] == 1, "THREAD COUNT")
            check_threads(state, state["observable"])
        config = cold["config"]
        check_threads(config, [])
        historical = lock["sources"][model]["config"]
        if model == "moirai2_small":
            from benchmark.models.moirai_models import NO_DEPS
            packages = lock["runtime"]["versions"]["venv-moirai"]["packages"]
            versions = {k.replace("-", "_"): v for k, v in packages}
            expected = dict(historical, torch_threads=1, no_deps_versions={k: versions[k] for k in NO_DEPS})
        else:
            expected = effective_config(model, historical)
        require(config == expected, "RECORDED CONFIGURATION")


# A/B must agree on immutable release and runtime evidence, and must be separate non-overlapping attempts.
def check_attempt(header: dict, rows: list, lock: dict, anchor: str) -> None:
    require(header["lock"] == anchor and header["environment"] == lock["runtime"]
            and header["release"] == lock["release"] and re.fullmatch("[a-f0-9]{64}", header["predictors"]),
            "RUN PROVENANCE")
    require(0 < header["seconds"] <= 3600 and 0 < header["limit"] <= 256 * MIB, "RUN LIMIT")
    audit_events(header["events"], rows, header, lock)


# Compare sealed runs only. Never load a model or promote a failed comparison to a quote.
def compare(args: argparse.Namespace, lock: dict, path: Path) -> str:
    first, second = read_run(args.first), read_run(args.second)
    a, b = first[0], second[0]
    validate_pair(a, b)
    require(a["end"] < b["start"] and (a["seconds"], a["limit"]) == (b["seconds"], b["limit"]),
            "OVERLAPPING OR INCONSISTENT ATTEMPTS")
    reports = compare_runs(first, second, lock)
    for header, rows in (first, second):
        check_attempt(header, rows, lock, args.expected_lock_sha256)
    attempts = [{k: h[k] for k in ("label", "run_id", "hashes", "start", "end")} for h in (a, b)]
    content = {"role": "comparison", "location": str(path), "release": lock["release"], "attempts": attempts,
               "lock": a["lock"], "predictors": a["predictors"], "cells": reports,
               "sources": lock["reports"], "created": utc()}
    require(len(canonical(content).encode()) + footprint(args.lock) < 512 * MIB, "COMPARISON BUDGET")
    return seal(path, content)


# One preparation invocation creates and authenticates all four local trees. Never resume an old fit.
def prepare(args: argparse.Namespace, lock: dict, path: Path, scratch: Path, start: float) -> str:
    progress = {}
    with (path / "conditions.txt").open("x", encoding="utf-8") as file:
        # Keep the preparation trace separate from all controlled latency measurements.
        def event(kind: str, **fields) -> None:
            print(canonical(dict(kind=kind, utc=utc(), **fields)), file=file, flush=True)

        monitor = Monitor(path, scratch, args, event, start)
        monitor.preflight()
        for model in TRAINED:
            for sensor in SENSORS:
                key = cell(model, sensor)
                job = {"model": model, "sensor": sensor, "lock": str(args.lock), "lock_sha": args.expected_lock_sha256,
                       "output": str(path)}
                answer = launch(dict(job, mode="fit"), monitor)
                receipt = dict(answer["receipt"], worker=answer["worker"], pid=answer["pid"],
                               cell=key, lock=args.expected_lock_sha256)
                verify_tree(path / key, receipt["tree"])
                anchor = save_json(path / f"{key}.json", receipt)
                answer = launch(dict(job, mode="restore", predictors=str(path), fit_sha=anchor), monitor)
                check_restoration(receipt["live"], answer["attempts"])
                verify_tree(path / key, receipt["tree"])
                progress[key] = {"fit_sha": anchor, "worker": answer["worker"], "restored": answer["attempts"]}
        monitor.tick(force=True, cpu=True)
    require(lock["release"] == release() and lock["runtime"] == runtime(), "PREPARATION DRIFT")
    manifest = {"role": "predictors", "location": str(path), "lock": args.expected_lock_sha256,
                "cells": progress, "trace_sha": sha256_file(path / "conditions.txt"),
                "release": lock["release"], "runtime": lock["runtime"], "created": utc()}
    check_budget(time.monotonic() - start, footprint(path, scratch) + len(canonical(manifest)) + MIB,
                 monitor.seconds, monitor.limit)
    anchor = seal(path, manifest)
    prepared(path, anchor, args.expected_lock_sha256, lock)
    check_budget(time.monotonic() - start, footprint(path, scratch), monitor.seconds, monitor.limit)
    return anchor


# Run exactly one fresh A or B. Validate the rows and all conditions before the final completion line.
def run(args: argparse.Namespace, lock: dict, path: Path, scratch: Path, start: float) -> None:
    prepared(args.predictors, args.expected_predictors_sha256, args.expected_lock_sha256, lock)
    label = args.run_label
    header = dict(label=label, run_id=uuid.uuid4().hex, lock=args.expected_lock_sha256,
                  predictors=args.expected_predictors_sha256, environment=lock["runtime"], release=lock["release"],
                  seconds=args.max_seconds, limit=args.max_mib * MIB, plan_sha=lock["fingerprints"]["plan"],
                  clock="perf_counter_ns", memory="macOS worker lifetime peak bytes",
                  cold="fresh process, uncontrolled filesystem cache", sampling_seconds={"health": 5, "load": 60})
    with Journal(path, header) as journal:
        monitor = Monitor(path, scratch, args, journal.event, start)
        monitor.preflight()
        last = 1
        for repeat, model, sensor in schedule(label):
            if last != repeat:
                monitor.tick(force=True, cpu=True)
                last = repeat
            launch(dict(mode="measure", label=label, model=model, sensor=sensor, repeat=repeat, output=str(path),
                        lock=str(args.lock), lock_sha=args.expected_lock_sha256, predictors=str(args.predictors),
                        predictors_sha=args.expected_predictors_sha256), monitor, journal)
        monitor.tick(force=True)
        rows = read_csv(journal.csv_path)
        parse_rows(rows, label, lock)
        monitor.tick(force=True)
        prepared(args.predictors, args.expected_predictors_sha256, args.expected_lock_sha256, lock)
        require(lock["release"] == release() and lock["runtime"] == runtime(), "RUNTIME DRIFT")
        locked(args.lock, args.expected_lock_sha256)
        monitor.tick(force=True, cpu=True)
        events = [json.loads(line) for line in journal.log_path.read_bytes().splitlines()[1:]]
        check_attempt(dict(header, events=events), rows, lock, args.expected_lock_sha256)
        check_budget(time.monotonic() - start, footprint(path, scratch) + 1024, monitor.seconds, monitor.limit)
        journal.finish()
    read_run(path)


# Every public action has its own explicit arguments. No implicit training or executable overrides.
def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Offline singleton cost measurements on a verified October panel.",
                                   allow_abbrev=False)
    actions = root.add_subparsers(dest="action", required=True)
    for name, description in (
        ("lock", "Verify October evidence, model pins and common origins without fitting or forecasting."),
        ("prepare", "Fit four local default predictors once and prove fresh-process restoration."),
        ("run", "Measure one complete independent session on idle AC power under caffeinate -i."),
        ("compare", "Verify and compare sealed A and B evidence without running models."),
    ):
        sub = actions.add_parser(name, help=description, description=description, allow_abbrev=False)
        sub.add_argument("--out", type=Path, required=True, help="New private directory outside the repository")
        if name == "lock":
            for key in ("snapshot", "results", "canonical", "supplement", "checkpoints"):
                sub.add_argument("--" + key, required=True, type=Path)
        else:
            sub.add_argument("--lock", required=True, type=Path)
            sub.add_argument("--expected-lock-sha256", required=True, help="Trusted external manifest SHA-256")
        if name in ("lock", "run"):
            sub.add_argument("--moirai-python", required=True, type=Path, help="venv-moirai/bin/python")
        if name in ("prepare", "run"):
            sub.add_argument("--max-seconds", required=True, type=int, help="Hard wall-clock stop budget")
            sub.add_argument("--max-mib", required=True, type=int, help="Temporary plus retained output limit")
        if name == "run":
            sub.add_argument("--predictors", required=True, type=Path, help="Trusted local preparation only")
            sub.add_argument("--expected-predictors-sha256", required=True, help="Trusted external manifest SHA-256")
            sub.add_argument("--run-label", required=True, choices=["A", "B"])
        if name == "compare":
            sub.add_argument("--first", required=True, type=Path, help="Sealed run A")
            sub.add_argument("--second", required=True, type=Path, help="Sealed run B")
    return root


# Translate controller termination into the same owned-worker cleanup as a keyboard interrupt.
def interrupt(signum: int, frame: object) -> None:
    raise InterruptedError(signum)


# Reserve a unique output before any compute. Preserve partial attempts and prohibit automatic retries.
def main(args: argparse.Namespace) -> None:
    start = time.monotonic()
    require(Path(sys.executable) == BENCH and Path.cwd() == ROOT, "RUN FROM REPOSITORY WITH BENCH INTERPRETER")
    if args.action in ("lock", "run"):
        check_interpreter(args.moirai_python)
    if args.action in ("prepare", "run"):
        seconds, mib = (1800, 4096) if args.action == "prepare" else (3600, 256)
        require(0 < args.max_seconds <= seconds and 0 < args.max_mib <= mib, "INVALID BUDGET")
        require(sys.platform == "darwin", "MACOS REQUIRED")
    output = safe(args.out)
    inputs = [safe(v) for k, v in vars(args).items() if isinstance(v, Path) and k not in ("out", "moirai_python")]
    require(not any(output.is_relative_to(p) for p in inputs), "OUTPUT INSIDE SOURCE")
    require(not any((p / "timings.csv").exists() or (p / "SHA256SUMS").exists()
                    for p in output.parents), "OUTPUT INSIDE EXISTING EVIDENCE")
    path = destination(output)
    if args.action == "lock":
        release()
        paths = {k: getattr(args, k) for k in ("snapshot", "results", "canonical", "supplement", "checkpoints")}
        content = dict(create_lock(paths), role="lock", location=str(path), created=utc())
        require(len(canonical(content)) < 511 * MIB, "LOCK BUDGET")
        anchor = seal(path, content)
        locked(path, anchor)
    else:
        lock = locked(args.lock, args.expected_lock_sha256)
        if args.action == "compare":
            anchor = compare(args, lock, path)
        else:
            require(runtime() == lock["runtime"], "ENVIRONMENT DRIFT")
            require(checkpoints(Path(lock["paths"]["checkpoints"])) == lock["checkpoints"], "MODEL DRIFT")
            scratch = destination(path.with_name(path.name + ".work"))
            if args.action == "prepare":
                anchor = prepare(args, lock, path, scratch, start)
            else:
                run(args, lock, path, scratch, start)
                anchor = None
            shutil.rmtree(scratch)
    if anchor:
        print("MANIFEST SHA256", anchor)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    os.umask(0o077)
    for terminate in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(terminate, interrupt)
    arguments = parser().parse_args()
    try:
        main(arguments)
    except (Exception, KeyboardInterrupt) as error:
        logger.error("STOPPED %s (%s)", arguments.action.upper(), failure(error))
        sys.exit(1)
