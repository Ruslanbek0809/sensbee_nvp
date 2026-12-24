# Authenticate neighbour sources and retain each eligible origin, including failed predictions.
# A cell is keyed by station, full recipe and visible days. The physical context stays on disk.
import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from benchmark import onboarding_inputs as shared
from benchmark import tasks
from benchmark.runner import short_target_recipe
from benchmark.snapshot import load_snapshot, sha256_file

logger = logging.getLogger(__name__)

SNAPSHOTS = {
    "october": ("sensbee-2026-10-01", "9e091e7b88ba2ed3891437b7edbdf7f7e0b29c4e5529f98bbdd93376a26a9366"),
    "external": ("external-2026-10-01", "74e5202a828dbf940148c2c9c42384742fcb8be5a37abc87af49c98959aeaeec"),
}
# The January snapshots don't exist when this code is frozen. Their identities, and the hashes of every run, come from the
# release inventory given with the report.
FILES = ("run.json", "metrics.csv", "origins.csv", "forecasts.csv.gz")
# SHA-256 of compact, sorted JSON filename-to-digest mappings for the original four files.
HISTORICAL = {
    "2026-10-05T232105Z_ag_naive": "4352867534d544a20f19a42b15d8f5b2173eb307e58c1722adc92b6259ed3336",
    "2026-10-05T232134Z_ag_snaive96": "e4fdf9d9193801591a7365def4f68de116b330077ec8ae80074107250307a425",
    "2026-10-13T104630Z_chronos2": "5f8dcc0908eb4521fb12feb2bb3aed885ca8933fc3450969e50f1c1b24098fe8",
    "2026-10-14T224219Z_chronos2+sun": "643f228b561b77b97f5ce7885e450372a95b04a1be41ef9713517b8cfe9db903",
    "2026-10-14T225056Z_chronos2+stations": "a0372b381b395cb83bef5e8db6f91e4ac02acba63439639f8cf7b3909353e49a",
    "2026-11-15T231826Z_ag_naive": "89b1425f35464a7b7a798e4c3c1d72302a1e4e38451730bd720ca41baccbc98e",
    "2026-11-15T231841Z_ag_snaive96": "658511f2f5aff8834f623d9cee4cde46490706d157a128c9716c78f72ccbddfb",
    "2026-11-15T233332Z_chronos2": "c099e33d105734e8a338f22ee4e683bb1c603ff99db110666a8da69af17a369f",
    "2026-11-16T002614Z_chronos2+stations": "9ee6c6cab60eda45d3a60c95f5a8e39700c6918f531c337922137aafa23becb8",
    "2026-12-15T024231Z_chronos2": "13e8d2f7476a4d117173003447fda6cf36413a3246c1e5331377d4d3506c9fa9",
    "2026-12-15T024439Z_chronos2": "bdded4562a6d05698ab40fbdec917480f570babe141cd39fae23142f2c25d4de",
    "2026-12-15T024559Z_chronos2+sun": "f4579fbcf44c55e0f4507c220a2c2e6f9eb159762954b84aa52b9bc623977a12",
    "2026-12-15T024941Z_chronos2+stations": "58f70c1a8ded17075e84181f17fbeddd78771cc82f1d65b933320a3caa36c562",
    "2026-12-15T030443Z_chronos2+sun": "ec44f4ab5e80534552565c3fe16cd4b2d1b1d0dff2ba865dcf3b74ffac69ce88",
    "2026-12-15T031302Z_chronos2+stations": "ef36d67be063fa427fd82e28d8d977bf41c06b33a739c2cdc934eda92d9a1bb0"
}


@dataclass
class Cell:
    run_id: str
    metrics: pd.DataFrame
    forecasts: pd.DataFrame
    counts: dict
    exclusions: dict
    physical: str = "28d"

    # Validity is independent of every outcome and of every other recipe.
    @property
    def origins(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.metrics.origin.unique()).sort_values()

    # Each metric address refers to the original CSV including its header.
    def prefix(self, horizon: int, origins: pd.DatetimeIndex) -> pd.DataFrame:
        return self.metrics[self.metrics.horizon_steps == horizon].set_index("origin").loc[origins]


# Intersect only the calendars involved in this comparison. The map passes its full roster here.
def paired(cells: list[Cell]) -> pd.DatetimeIndex:
    common = cells[0].origins
    for cell in cells[1:]:
        common = common.intersection(cell.origins)
    return common.sort_values()


# Check run bytes against the historical pins or a separately retained release inventory. Without historical pins
# (later: a January set) every run must be in the inventory.
def _authenticate(folder: Path, padded: dict | None, later: bool = False) -> tuple[dict, dict]:
    hashes = {name: sha256_file(folder / name) for name in FILES}
    data = (folder / "run.json").read_bytes()
    record = json.loads(data)
    run_id = record["run_id"]
    if run_id != folder.name or hashlib.sha256(data).hexdigest() != hashes["run.json"]:
        raise ValueError("RUN ID OR RECORD MISMATCH")
    if later or record["model"].startswith("chronos2_new"):
        if (not padded or padded["runs"].get(run_id) != hashes or padded["commit"] != record["code"]["commit"]):
            raise ValueError("PADDED RELEASE LOCK MISMATCH")
    else:
        encoded = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
        if HISTORICAL.get(run_id) != hashlib.sha256(encoded).hexdigest():
            raise ValueError("HISTORICAL SOURCE LOCK MISMATCH")
    if record["forecasts_sha256"] != hashes["forecasts.csv.gz"]:
        raise ValueError("FORECAST HASH MISMATCH")
    return record, hashes


# Validate the mask first. Only the copy passed to the ordinary recipe checks loses the mask fields.
def _validate(record: dict, identity: dict, task_set: str, roster: dict) -> int | None:
    params = record["model_params"]
    model = record["model"]
    days = None
    ordinary = record
    if model.startswith("chronos2_new"):
        if record.get("task_set") != task_set:
            raise ValueError("PADDED TASK SET MISMATCH")
        days = params["target_days"]
        weather = {s: roster[s] for s in tasks.set_stations(task_set)}
        cov = (record["covariates"] or {}).get("set")
        name, mask = short_target_recipe(days, tuple(record["context_days"]), weather, task_set, cov)
        if model != name or any(params.get(k) != v for k, v in mask.items()):
            raise ValueError("INVALID PADDED IDENTITY OR MASK")
        params = {k: v for k, v in params.items() if k not in mask}
        ordinary = dict(record, model="chronos2" + (f"+{cov}" if cov else ""), model_params=params)
        roster = weather
    if model.startswith("chronos2"):
        allowed = {*shared.MODEL_SETTINGS["chronos2"], "model_id", "revision", "device", "dtype", "point_only",
                   "batch_size", "torch_threads"}
        if (set(params) != allowed or params["batch_size"] != 256 or params["torch_threads"] != 5
                or record["model_info"]["chronos-forecasting"] != "2.3.2"):
            raise ValueError("INVALID ORDINARY OR PADDED CHRONOS SETTINGS")
    shared._metadata(ordinary, identity, task_set, roster)
    return days


# Recover physical addresses independently of the chronological sort in the shared grid check.
def _addresses(folder: Path, metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return metrics.assign(metric_line=pd.Series(dtype=int))
    keys = ["sensor", "context", "origin", "horizon_steps"]
    lines = pd.read_csv(folder / "metrics.csv", usecols=keys, parse_dates=["origin"])
    lines["metric_line"] = lines.index + 2
    return metrics.merge(lines, on=keys, how="left", validate="one_to_one")


# Verify all sensors in historical runs before restricting analysis to the three weather stations.
def load_inputs(run_dirs: list[Path], snapshot: Path, task_set: str, padded: dict | None = None,
                outages: Path | tasks.OutageFile | None = None) -> tuple[dict, dict]:
    later = task_set in tasks.LATER_SETS
    pins = (padded or {}).get("snapshots", {}) if later else SNAPSHOTS
    if task_set not in pins or sha256_file(snapshot / "manifest.json") != pins[task_set][1]:
        raise ValueError("UNAPPROVED SNAPSHOT")
    snapshot_id, digest = pins[task_set]
    identity = {"id": snapshot_id, "manifest_sha256": digest}
    if later and shared.snapshot_identity(snapshot, task_set) != identity:
        raise ValueError("UNAPPROVED SNAPSHOT")
    if later:
        outages = tasks.read_outages(outages)
    raw = load_snapshot(snapshot)
    roster, _ = tasks.task_set(task_set, snapshot, outages, frames=raw)
    series = {s: tasks.target_series(raw[s], task) for s, task in roster.items()}
    cells, sources = {}, {}
    for folder in sorted(run_dirs, key=lambda p: p.name):
        record, hashes = _authenticate(folder, padded, later)
        visible = _validate(record, identity, task_set, roster)
        if later:
            outages.verify(record)
        run_id, model = record["run_id"], record["model"]
        shared._verify_covariates(record, roster, raw, series, task_set)
        metrics, forecasts = shared._read(folder, record, roster, series)
        metrics = _addresses(folder, metrics)
        calendar = pd.read_csv(folder / "origins.csv", parse_dates=["origin"])
        by_metric = metrics.groupby(["sensor", "context"])
        by_forecast = forecasts.groupby(["sensor", "context"])
        for sensor in tasks.set_stations(task_set):
            excluded = calendar[(calendar.sensor == sensor) & ~calendar.valid]
            reasons = dict(zip(excluded.origin, excluded.reason))
            for physical in record["context_days"]:
                key = (sensor, model, visible or physical)
                if key in cells:
                    raise ValueError("OVERLAPPING SOURCE CONTEXTS")
                label = f"{physical}d"
                counts = record["counts"][sensor]
                m = by_metric.get_group((sensor, label)) if counts["valid"] else metrics.iloc[:0]
                f = by_forecast.get_group((sensor, label)) if counts["valid"] else forecasts.iloc[:0]
                cells[key] = Cell(run_id, m, f, counts, reasons, label)
        sources[run_id] = dict(record, hashes=hashes)
    logger.info("VERIFIED %d NEIGHBOUR SOURCES FOR %s", len(sources), task_set)
    return cells, sources
