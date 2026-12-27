#!/usr/bin/env python3
# Replays and scores the self-correcting bands (benchmark/feedback*.py). Five separate modes, each writing one new
# folder:
# - --inventory: every scheduled time of both periods with the decision of the benchmark and the causal history, after
#   checking the stored runs. Also compares the fixed arm with the stored widened runs.
# - --generate-causal: forecasts for the causal history, one origin per call. The only mode that runs a model.
# - --select: all settings on the validation period of one history. The causal selection is the one that counts, the
#   benchmark one is a diagnostic.
# - --replay: the locked settings on the test period of one history, starting from its own validation states. With
#   --period january on the period after the October snapshot, starting from the states of the October replay.
# - --by-history: the factor each history length needs (descriptive).
#
# Nothing falls back: a missing file, a source of another period or an option of another mode stops the command.
# - --generate-causal needs an authorization file: {"period", "snapshot_manifest_sha256", "availability_sha256",
#   "commit", "numerical_path": "single-origin", "max_issues", "approved_by", "approved_on"}.
# - Everything on the test period needs the causal selection and its approval: {"selection_sha256",
#   "benchmark_sums_sha256", "approved_by", "approved_on"}. benchmark_sums_sha256 is the hash of the SHA256SUMS of the
#   benchmark selection folder, or null while there is none.
# - The later period also needs --previous-snapshot (the October snapshot; its rows must be in the later one unchanged)
#   and --outages (benchmark/tasks.py:load_outages), which must name the same outages as the availability file. Its
#   approval has two more fields, october_causal_sums_sha256 and october_benchmark_sums_sha256: the hashes of the
#   SHA256SUMS of the two October replays. Only its causal history can confirm claim 6b.
#
# Output: scope.json says what the folder is, SHA256SUMS covers every file that a repeat must reproduce, and run.json
# holds the time, the machine and the code. SHA256SUMS is written last, so a folder without it is incomplete.
#
# Usage (from sensbee_nvp/, <S> = the snapshot folder):
#   feedback_bands.py --inventory --snapshot <S> --sources <json> --results <runs> --availability <json> --out <new>
#   feedback_bands.py --generate-causal --period validation --snapshot <S> --availability <json> \
#       --authorization <json> --out <new>
#   feedback_bands.py --select --trajectory causal --snapshot <S> --availability <json> --causal <folder> --out <new>
#   feedback_bands.py --replay --trajectory causal --snapshot <S> --availability <json> --causal <folder> \
#       --selection <folder> --approval <json> --out <new>
#   feedback_bands.py --by-history --snapshot <S> --sources <json> --results <runs> --selection <folder> \
#       --approval <json> --out <new>
# The benchmark history takes --sources and --results in place of --availability and --causal, and its replay also
# --states <benchmark selection folder>. The later period, where --continues replaces --states:
#   feedback_bands.py --generate-causal --period january --snapshot <J> --previous-snapshot <S> --outages <json> \
#       --availability <json> --selection <folder> --approval <json> --authorization <json> --out <new>
#   feedback_bands.py --replay --period january --trajectory causal --snapshot <J> --previous-snapshot <S> \
#       --outages <json> --availability <json> --causal <folder> --selection <folder> --approval <json> \
#       --continues <October replay folder> --out <new>

import argparse
import dataclasses
import hashlib
import json
import logging
import os
import platform
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark import feedback_replay as fr, feedback_report as report, tasks  # noqa: E402
from benchmark.feedback import RECIPES  # noqa: E402
from benchmark.snapshot import TIME_FORMAT, git_state, load_snapshot, sha256_file, write_raw_csv  # noqa: E402
from benchmark.tasks import (  # noqa: E402
    STEP, OutageFile, SensorTask, check_season_output, period_bounds, read_outages,
)

logger = logging.getLogger(__name__)

ARMS = ("raw", "fixed", *report.CANDIDATES)
SUMS = "SHA256SUMS"
SINGLE = "single-origin"  # the numerical path of generated forecasts: one origin per model call
WEIGHTS_SHA256 = "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42"
AUTH_FIELDS = {"period", "snapshot_manifest_sha256", "availability_sha256", "commit", "numerical_path", "max_issues"}
HISTORY = {"benchmark": {"sources", "results"}, "causal": {"availability", "causal"}}
MODES = {"inventory": {"sources", "results", "availability"},
         "generate_causal": {"period", "availability", "authorization"},
         "select": {"trajectory"}, "replay": {"trajectory", "selection", "approval"},
         "by_history": {"sources", "results", "selection", "approval"}}


# The options a call needs besides --snapshot and --out, given its mode, history and period.
def needed(args: argparse.Namespace) -> set[str]:
    out = set(MODES[args.mode])
    if args.trajectory is not None and "trajectory" in out:
        out |= HISTORY[args.trajectory]
        if args.mode == "replay" and args.trajectory == "benchmark":
            out.add("states")
    if args.mode == "generate_causal" and args.period in ("test", fr.LATER):
        out |= {"selection", "approval"}
    if args.mode in ("generate_causal", "replay") and args.period == fr.LATER:
        out |= {"period", "previous_snapshot", "outages"}
        if args.mode == "replay":
            out = out - {"states"} | {"continues"}
    return out


# Reads the command line. Every needed option must be there and no other one.
def parse(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay and score self-correcting bands", allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in MODES:
        mode.add_argument(f"--{name.replace('_', '-')}", dest="mode", action="store_const", const=name)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="a new folder")
    parser.add_argument("--trajectory", choices=fr.TRAJECTORIES)
    parser.add_argument("--period", choices=(*fr.PERIODS, fr.LATER))
    parser.add_argument("--limit", type=int, help="generate only the first issues per sensor and recipe (timing)")
    for name in ("sources", "results", "availability", "authorization", "causal", "selection", "approval", "states",
                 "previous-snapshot", "outages", "continues"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args(argv)
    given = {k for k, v in vars(args).items() if v is not None} - {"mode", "snapshot", "out"}
    want = needed(args)
    if given - {"limit"} != want or ("limit" in given and (args.mode != "generate_causal" or args.limit < 1)):
        parser.error(f"--{args.mode.replace('_', '-')} needs exactly {sorted(want)}, got {sorted(given)}")
    return args


# --- Reading earlier folders --------------------------------------------------------------------------------------

# Checks a folder of this script against its SHA256SUMS and returns its scope.
def read_folder(folder: Path, mode: str, **expected: object) -> dict:
    listed = dict(reversed(line.split("  ", 1)) for line in (folder / SUMS).read_text().splitlines())
    present = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()} - {SUMS, "run.json"}
    if present != set(listed):
        raise ValueError(f"FILES OF {folder.name} DIFFER FROM ITS {SUMS}")
    for name, digest in listed.items():
        if sha256_file(folder / name) != digest:
            raise ValueError(f"HASH MISMATCH for {folder.name}/{name}")
    scope = json.loads((folder / "scope.json").read_text())
    wrong = sorted(k for k, v in {"schema": fr.SCHEMA, "mode": mode, **expected}.items()
                   if k not in scope or type(scope[k]) is not type(v) or scope[k] != v)
    if wrong:
        raise ValueError(f"{folder.name} IS NOT THE NEEDED {mode} FOLDER: {wrong} differ")
    return scope


# An owner's decision file: exactly these fields, signed and dated.
def read_decision(path: Path, fields: set[str]) -> dict:
    return check_decision(json.loads(path.read_text()), fields, path.name)


# Apply the same requirements to the decision embedded in a generation receipt.
def check_decision(decision: dict, fields: set[str], name: str) -> dict:
    if not isinstance(decision, dict) or set(decision) != fields | {"approved_by", "approved_on"}:
        raise ValueError(f"{name} NEEDS EXACTLY {sorted(fields | {'approved_by', 'approved_on'})}")
    if not isinstance(decision["approved_by"], str) or not decision["approved_by"].strip():
        raise ValueError(f"{name} NAMES NOBODY")
    datetime.strptime(decision["approved_on"], "%Y-%m-%d")
    return decision


# What the later period adds: its tasks, the main sensors without one and why, the outage file, and the identity of the
# October snapshot that the settings and starting states come from.
@dataclasses.dataclass(frozen=True)
class Later:
    roster: dict[str, SensorTask]
    absent: dict[str, str]
    outages: OutageFile
    previous: dict

    # How the output folders name it.
    @property
    def scope(self) -> dict:
        return {"previous_snapshot": self.previous, "outages_sha256": self.outages.sha256, "absent": self.absent}


# Reads and checks the later period's inputs. None for the other periods.
def read_later(args: argparse.Namespace, frames: dict) -> Optional[Later]:
    if args.period != fr.LATER:
        return None
    until = pd.Timestamp(json.loads((args.previous_snapshot / "manifest.json").read_text())["until"])
    fr.check_history(load_snapshot(args.previous_snapshot), frames, until)
    outages = read_outages(args.outages)
    return Later(*fr.later_tasks(args.snapshot, outages, frames), outages, fr.snapshot_identity(args.previous_snapshot))


# The locked picks per recipe from the causal selection, after checking the owner's approval of exactly this file.
def read_selection(args: argparse.Namespace, snapshot: dict) -> tuple[dict, dict, dict]:
    read_folder(args.selection, "select", trajectory="causal", period="validation", snapshot=snapshot)
    fields = {"selection_sha256", "benchmark_sums_sha256"}
    if args.period == fr.LATER:
        fields |= {f"october_{name}_sums_sha256" for name in fr.TRAJECTORIES}
    approval = read_decision(args.approval, fields)
    data = (args.selection / "selection.json").read_bytes()
    if approval["selection_sha256"] != hashlib.sha256(data).hexdigest():
        raise ValueError("THE APPROVAL IS FOR ANOTHER SELECTION")
    selection = json.loads(data)
    states = selection["states"]
    names = {state_name(s, r) for r, sensors in fr.populations().items() for s in sensors}
    if set(states) != names or not all(isinstance(d, str) and d for d in states.values()):
        raise ValueError("INCOMPLETE APPROVED STATE LIST")
    return {recipe: entry["picks"] for recipe, entry in selection["recipes"].items()}, approval, states


# --- Writing ------------------------------------------------------------------------------------------------------

# A table in a fixed row order.
def ordered(rows: list[dict] | pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    return frame.sort_values(keys, ignore_index=True, kind="stable") if len(frame) else frame


# A table with its times as text. Each different time is formatted once: the logs repeat a few hundred of them often.
def stamped(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy()
    for column in out.columns[[pd.api.types.is_datetime64_dtype(t) for t in out.dtypes]]:
        codes, times = pd.factorize(out[column])
        out[column] = pd.Categorical.from_codes(codes, pd.DatetimeIndex(times).strftime(TIME_FORMAT))
    return out


# Writes one result folder: tables (csv, or csv.gz by name), JSON files, checkpoints by name, the scope, the run record
# and last the hashes.
def write(out: Path, scope: dict, tables: dict[str, pd.DataFrame], documents: dict[str, dict],
          states: dict[str, str], run: dict) -> Path:
    out.mkdir(parents=True)
    for name, table in tables.items():
        if name.endswith(".gz"):
            write_raw_csv(stamped(table), out / name)
        else:
            stamped(table).to_csv(out / name, index=False)
    if states:
        (out / "state").mkdir()
    for name, text in states.items():
        (out / "state" / name).write_text(text)
    for name, value in {**documents, "scope.json": scope}.items():
        (out / name).write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    files = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    sums = "".join(f"{sha256_file(out / name)}  {name}\n" for name in files)
    (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    (out / SUMS).write_text(sums)
    return out


# --- Histories ----------------------------------------------------------------------------------------------------

# Each run is a direct child of the results folder. The reader also checks its four files.
def source_path(root: Path, name: str) -> Path:
    path = root / name
    if not name or Path(name).name != name or name == ".." or path.is_symlink() or not path.is_dir():
        raise ValueError(f"INVALID SOURCE PATH {name}")
    return path


# The stored runs of the source inventory: {"runs": [{"recipe", "period", "run", "files": {name: sha256}}], "fixed":
# [...]}. Returns the checked cells per (recipe, period) for the wanted ones.
def read_sources(args: argparse.Namespace, wanted: set[tuple[str, str]], frames: dict,
                 later: Optional[Later] = None) -> tuple[dict, dict, list[dict]]:
    inventory = json.loads(args.sources.read_text())
    entries = {}
    for entry in inventory["runs"]:
        key = entry["recipe"], entry["period"]
        if key in entries:
            raise ValueError(f"TWO SOURCES for {key}")
        entries[key] = entry
    missing = sorted(wanted - set(entries))
    if missing:
        raise ValueError(f"NO SOURCE for {missing}")
    own = None if later is None else (later.roster, later.outages)
    cells = {key: fr.read_run(source_path(args.results, entries[key]["run"]), entries[key]["files"], *key,
                              args.snapshot, frames, own)
             for key in sorted(wanted)}
    return cells, {key: entries[key] for key in sorted(wanted)}, inventory.get("fixed", [])


# One replayed sensor and recipe: the final position, the log, the outcomes used for scoring, and whether a restart from
# the middle was compared (not when an outage of unknown date stops the history before that).
@dataclasses.dataclass
class Replayed:
    position: fr.Position
    log: fr.Log
    truth: pd.Series
    end: pd.Timestamp
    task: SensorTask
    restart_checked: bool = False


# Verify the generated model independently of the folder's own checksums. No model is loaded here.
def check_generation(folder: Path, scope: dict, calls: int) -> None:
    from benchmark.models import CHRONOS2
    from benchmark.models.mask_models import recent_mask_forecaster
    from benchmark.onboarding_inputs import MODEL_SETTINGS

    model = scope["model"]
    threads = model["params"].get("torch_threads")
    params = {**MODEL_SETTINGS["chronos2"], "model_id": CHRONOS2[0], "revision": CHRONOS2[1],
              "device": "cpu", "dtype": "float32", "batch_size": 256, "torch_threads": threads, "point_only": False}
    _, mask = recent_mask_forecaster(lambda: (None, params), fr.OPEN_THRESHOLD, "chronos2")
    expected = {"params": params, "mask": mask, "weights_sha256": WEIGHTS_SHA256}
    if type(threads) is not int or threads < 1 or fr.canonical(model) != fr.canonical(expected):
        raise ValueError("GENERATED MODEL OR CHECKPOINT DIFFERS FROM THE PIN")
    path = folder / "run.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("MISSING GENERATION RECEIPT")
    receipt = json.loads(path.read_text())
    code = receipt["code"]
    decision = check_decision(receipt["authorization"], AUTH_FIELDS, "GENERATION RECEIPT")
    required = {"period": scope["period"], "snapshot_manifest_sha256": scope["snapshot"]["manifest_sha256"],
                "availability_sha256": scope["availability_sha256"], "commit": code["commit"], "numerical_path": SINGLE}
    if (receipt["mode"] != "generate_causal" or code["dirty"] is not False or code["repo"] != "sensbee_nvp"
            or not re.fullmatch("[0-9a-f]{40}", code["commit"]) or decision != scope["authorization"]
            or any(decision[k] != v for k, v in required.items()) or type(decision["max_issues"]) is not int
            or calls > decision["max_issues"] or receipt["forecasts"] != calls):
        raise ValueError("GENERATION RECEIPT DOES NOT MATCH THE AUTHORIZED FORECASTS")


# decide(), observe(), forecast() per (sensor, recipe) of one history and period, and what identifies the source.
def history_source(args: argparse.Namespace, period: str, snapshot: dict, frames: dict,
                   later: Optional[Later] = None) -> tuple[dict, dict]:
    roster, window = (tasks.TASKS, period) if later is None else (later.roster, "test")
    pairs = [(sensor, recipe) for recipe, sensors in fr.populations().items() for sensor in sensors if sensor in roster]
    if args.trajectory == "benchmark":
        cells, entries, _ = read_sources(args, {(recipe, period) for _, recipe in pairs}, frames, later)
        parts = {}
        for s, r in pairs:
            cell = cells[r, period][s, fr.CONTEXT]
            feed = fr.Feed(frames, s, roster[s], r)
            parts[s, r] = feed, *fr.benchmark(feed, window, cell.context_days), cell.forecast
        return parts, {"runs": [entries[key] for key in sorted(entries)]}
    availability = fr.load_availability(args.availability, snapshot["id"])
    if later is not None:
        fr.check_outages(availability, later.outages, snapshot["id"])
    scope = read_folder(args.causal, "generate_causal", period=period, snapshot=snapshot, partial=False, limit=None,
                        trajectory="causal", numerical_path=SINGLE, seed=0, availability_sha256=availability.sha256,
                        **({} if later is None else later.scope))
    source = fr.read_causal(args.causal / "issues.csv", args.causal / "forecasts.csv.gz")
    check_generation(args.causal, scope, len(source.raw))
    ledger = source.ledger.set_index(["sensor", "recipe", "issue"])
    parts, scheduled = {}, 0
    for s, r in pairs:
        # Only retrospective scoring sees the complete list. Decisions use the prefix and dated availability.
        exclusions = tuple((str(o.start), str(o.end), "outage") for o in availability.outages if o.sensor == s)
        feed = fr.Feed(frames, s, dataclasses.replace(roster[s], exclusions=exclusions), r)
        decide, observe = fr.causal(feed, r, availability)
        for now in fr.scheduled_issues(*period_bounds(roster[s], window)):
            scheduled += 1
            key = s, r, now
            if key not in ledger.index:
                raise ValueError(f"MISSING SCHEDULED ISSUE IN LEDGER {key}")
            status = ledger.at[key, "status"]
            blocked = availability.unresolved(s, now)
            reason = "unresolved_outage" if blocked else decide(now).reason
            if (reason == "ok") != (key in source.raw):
                raise ValueError(f"FORECAST DOES NOT MATCH ELIGIBILITY AT {key}")
            if reason == "ok":
                expected = status, "" if status == "ok" else status
            else:
                expected = "blocked" if blocked else "skipped", reason
            if (status, ledger.at[key, "reason"]) != expected:
                raise ValueError(f"ISSUE LEDGER DISAGREES WITH THE SCHEDULE AT {key}")
        parts[s, r] = feed, decide, observe, source.cell(s, r)
    if len(ledger) != scheduled:
        raise ValueError("EXTRA ISSUES IN GENERATED LEDGER")
    return parts, {"causal_sums_sha256": sha256_file(args.causal / SUMS), "availability_sha256": availability.sha256}


# What a saved position must agree on to be continued by this call.
def identity(args: argparse.Namespace, snapshot: dict, sensor: str, recipe: str) -> dict:
    return {"trajectory": args.trajectory, "sensor": sensor, "recipe": recipe, "context_days": fr.CONTEXT,
            "snapshot_manifest_sha256": snapshot["manifest_sha256"]}


# The file name of a saved position.
def state_name(sensor: str, recipe: str) -> str:
    return f"{sensor}__{recipe}.json"


# Replays the rest from a checkpoint saved in the middle and stops if anything differs from the uninterrupted run.
def check_restart(saved: Path, whole: Replayed, start: pd.Timestamp, parts: tuple) -> None:
    middle = fr.resume(saved, whole.position.identity)
    final, rest = fr.replay(middle, start, whole.end, *parts[1:])
    for name, key in (("issues", "issue"), ("contributions", "update"), ("trajectory", "time")):
        tail = [row for row in getattr(whole.log, name) if row[key] > middle.clock]
        if json.dumps(tail, default=str) != json.dumps(getattr(rest, name), default=str):
            raise ValueError(f"A RESTART AT {middle.clock} GIVES OTHER {name}")
    if fr.canonical(fr.encode_position(final)) != fr.canonical(fr.encode_position(whole.position)):
        raise ValueError(f"A RESTART AT {middle.clock} GIVES ANOTHER STATE")


# Replays every sensor and recipe over one period. positions: the starting position per (sensor, recipe).
def replay_all(parts: dict, period: str, positions: dict, verify_restart: bool) -> dict:
    out = {}
    for (sensor, recipe), part in parts.items():
        start, end = period_bounds(part[0].task, period)
        issues = fr.scheduled_issues(start, end)
        middle = issues[len(issues) // 2]
        with tempfile.TemporaryDirectory() as folder:
            saved = Path(folder) / "middle.json"

            def after(position: fr.Position) -> None:
                if verify_restart and position.clock == middle:
                    fr.checkpoint(saved, position)

            position, log = fr.replay(positions[sensor, recipe], start, end, *part[1:], after)
            out[sensor, recipe] = Replayed(position, log, part[0].truth(end), end, part[0].task)
            if saved.exists():
                check_restart(saved, out[sensor, recipe], start, part)
                out[sensor, recipe].restart_checked = True
        logger.info(f"REPLAYED {recipe} on {sensor}: {len(log.raw)} of {len(issues)} times issued")
    return out


# The log tables of all replays with their keys, in a fixed order, and the scores.
def tables(replayed: dict, trajectory: str) -> dict[str, pd.DataFrame]:
    parts: dict[str, list] = {"issues": [], "contributions": [], "trajectory": [], "scores": []}
    for (sensor, recipe), one in replayed.items():
        rows = {"issues": one.log.issues, "contributions": one.log.contributions + fr.waiting_rows(one.position),
                "trajectory": one.log.trajectory}
        found = {name: pd.DataFrame(value) for name, value in rows.items()}
        found["scores"] = report.score(one.log, one.truth, one.task, one.end)
        for name, frame in found.items():
            if len(frame):
                frame.insert(0, "trajectory", trajectory)
                frame.insert(1, "recipe", recipe)
                frame.insert(2, "sensor", sensor)
                parts[name].append(frame)
    out = {name: pd.concat(frames, ignore_index=True) for name, frames in parts.items()}
    c = out["contributions"]
    c.insert(5, "target", c["issue"] + pd.to_timedelta((c["step"] - 1) * STEP))
    c.insert(6, "completed_at", c["target"] + STEP)
    c.insert(7, "available_at", c["completed_at"].where(c["y"].notna()))
    out["issues"]["horizon_leaves_period"] = [
        time + tasks.GUARD > replayed[sensor, recipe].end for time, sensor, recipe in
        zip(out["issues"]["issue"], out["issues"]["sensor"], out["issues"]["recipe"])]
    base = ["recipe", "sensor"]
    return {"issues": ordered(out["issues"], [*base, "issue"]),
            "contributions": ordered(c, [*base, "arm", "target", "issue", "step"]),
            "trajectory": ordered(out["trajectory"], [*base, "arm", "time"]),
            "scores": ordered(out["scores"], [*base, "arm", "issue"])}


# --- Modes --------------------------------------------------------------------------------------------------------

# --inventory
def run_inventory(args: argparse.Namespace, snapshot: dict, frames: dict) -> tuple:
    availability = fr.load_availability(args.availability, snapshot["id"])
    cells, entries, fixed = read_sources(args, {(r, p) for r in RECIPES for p in fr.PERIODS}, frames)
    rows = [row for (recipe, period), found in cells.items() for sensor in fr.populations()[recipe]
            for row in fr.inventory(fr.Feed(frames, sensor, tasks.TASKS[sensor], recipe), recipe, period,
                                    found[sensor, fr.CONTEXT], availability)]
    if sorted((e["recipe"], e["period"]) for e in fixed) != sorted((r, "validation") for r in RECIPES):
        raise ValueError("FIXED REFERENCES MUST COVER EACH VALIDATION RECIPE ONCE")
    parity = [fr.fixed_parity(cells[e["recipe"], "validation"], source_path(args.results, e["run"]),
                              e["files"], e["recipe"]) for e in fixed]
    scope = {"runs": [entries[key] for key in sorted(entries)], "fixed": sorted(fixed, key=lambda e: e["recipe"]),
             "availability_sha256": availability.sha256}
    return scope, {"inventory.csv": ordered(rows, ["recipe", "sensor", "issue"]),
                   "parity.csv": ordered(parity, ["recipe"])}, {}, {}


# The forecasters of the three recipes on one loaded Chronos-2, and what they are. Reads the local cache only.
def build_forecasters() -> tuple[dict, dict]:
    from huggingface_hub import try_to_load_from_cache

    from benchmark.models import ZERO_SHOT, library_versions
    from benchmark.models.mask_models import recent_mask_forecaster
    model_id, revision, weights = ZERO_SHOT["chronos2"].weights
    path = try_to_load_from_cache(model_id, weights, revision=revision)
    if not isinstance(path, str):
        raise ValueError(f"{model_id} at {revision} IS NOT IN THE LOCAL CACHE")
    if sha256_file(Path(path)) != WEIGHTS_SHA256:
        raise ValueError("CHRONOS-2 CHECKPOINT DOES NOT MATCH THE PIN")
    base, params = ZERO_SHOT["chronos2"].build()
    mask, mask_params = recent_mask_forecaster(lambda: (base, params), fr.OPEN_THRESHOLD, "chronos2")
    return {"chronos2": base, fr.STATIONS: base, fr.MASK: mask}, {
        "params": params, "mask": mask_params, "weights_sha256": WEIGHTS_SHA256,
        "versions": library_versions()}


# --generate-causal. Counts the calls before the model is loaded and stops above the authorized number.
def run_generate(args: argparse.Namespace, snapshot: dict, frames: dict) -> tuple:
    availability = fr.load_availability(args.availability, snapshot["id"])
    code = git_state()
    decision = read_decision(args.authorization, AUTH_FIELDS)
    expected = {"period": args.period, "snapshot_manifest_sha256": snapshot["manifest_sha256"],
                "availability_sha256": availability.sha256, "commit": code["commit"], "numerical_path": SINGLE}
    wrong = sorted(k for k, v in expected.items() if decision[k] != v)
    if wrong or code["dirty"] is not False:
        raise ValueError(f"NOT AUTHORIZED: {wrong or 'uncommitted code'}")
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise ValueError("SET HF_HUB_OFFLINE=1: generation uses the local model only")
    later = read_later(args, frames)
    if later is not None:
        fr.check_outages(availability, later.outages, snapshot["id"])
    if args.period != "validation":
        read_selection(args, snapshot if later is None else later.previous)
    roster, window = (tasks.TASKS, args.period) if later is None else (later.roster, "test")
    pairs = [(s, r) for r, sensors in fr.populations().items() for s in sensors if s in roster]
    feeds = {(s, r): fr.Feed(frames, s, roster[s], r) for s, r in pairs}
    calls = 0
    for (sensor, recipe), feed in feeds.items():
        decide, _ = fr.causal(feed, recipe, availability)
        possible = sum(not availability.unresolved(sensor, now) and decide(now).reason == "ok"
                       for now in fr.scheduled_issues(*period_bounds(roster[sensor], window)))
        calls += possible if args.limit is None else min(possible, args.limit)
    if type(decision["max_issues"]) is not int or calls > decision["max_issues"]:
        raise ValueError(f"{calls} FORECASTS NEEDED, {decision['max_issues']} AUTHORIZED")
    started = time.perf_counter()
    forecasters, model = build_forecasters()
    seconds = {"load": round(time.perf_counter() - started, 3)}
    rows, raws = [], {}
    for (sensor, recipe), feed in feeds.items():
        started = time.perf_counter()
        found, forecasts = fr.generate(feed, recipe, *period_bounds(roster[sensor], window), availability,
                                       forecasters[recipe], args.limit)
        seconds[f"{sensor}, {recipe}"] = round(time.perf_counter() - started, 3)
        rows += found
        raws.update({(sensor, recipe, issue): raw for issue, raw in forecasts.items()})
    scope = {"trajectory": "causal", "period": args.period, "availability_sha256": availability.sha256,
             "numerical_path": SINGLE, "seed": 0, "partial": args.limit is not None, "limit": args.limit,
             "model": {k: model[k] for k in ("params", "mask", "weights_sha256")},
             "authorization": decision, **({} if later is None else later.scope)}
    return scope, {"issues.csv": ordered(rows, ["recipe", "sensor", "issue"]),
                   "forecasts.csv.gz": fr.forecast_table(raws)}, {}, {}, {
        "authorization": decision, "forecasts": len(raws), "seconds": seconds, "versions": model["versions"]}


# --select
def run_select(args: argparse.Namespace, snapshot: dict, frames: dict) -> tuple:
    parts, source = history_source(args, "validation", snapshot, frames)
    starts = {s: period_bounds(tasks.TASKS[s], "validation")[0] for s, _ in parts}
    positions = {(s, r): fr.start_position(identity(args, snapshot, s, r), r, list(ARMS),
                                           fr.season_of(tasks.TASKS[s].kind, starts[s])) for s, r in parts}
    replayed = replay_all(parts, "validation", positions, verify_restart=False)
    out = tables(replayed, args.trajectory)
    chosen, candidates = report.select(out["scores"], starts)
    states = {state_name(s, r): fr.checkpoint_text(one.position) for (s, r), one in replayed.items()}
    test = {s: period_bounds(tasks.TASKS[s], "test")[0] for s, _ in parts}
    selection = {"trajectory": args.trajectory,
                 "role": "selection" if args.trajectory == "causal" else "diagnostic, selects nothing",
                 "recipes": {r: {**entry, "settings_older_than_test": report.chronological(r, test)}
                             for r, entry in chosen.items()},
                 "settled": {"target": 0.80, "tie": float(report.TIE), "run_in_days": report.RUN_IN_DAYS},
                 "source": source,
                 "states": {name: hashlib.sha256(text.encode()).hexdigest() for name, text in states.items()}}
    scope = {"trajectory": args.trajectory, "period": "validation", "source": source}
    files = {"selection.csv": candidates, "issues.csv": out["issues"], "contributions.csv.gz": out["contributions"],
             "trajectory.csv": out["trajectory"], "origin_scores.csv.gz": out["scores"]}
    return scope, files, {"selection.json": selection}, states


# --replay
def run_replay(args: argparse.Namespace, snapshot: dict, frames: dict) -> tuple:
    later = read_later(args, frames)
    origin = snapshot if later is None else later.previous
    picks, approval, approved_states = read_selection(args, origin)
    folder = args.selection
    if later is not None:
        folder = args.continues
        read_folder(folder, "replay", trajectory=args.trajectory, period="test", snapshot=origin,
                    selection_sha256=approval["selection_sha256"])
        if approval[f"october_{args.trajectory}_sums_sha256"] != sha256_file(folder / SUMS):
            raise ValueError("THE APPROVAL IS FOR OTHER OCTOBER STATES")
        listed = (line.split("  ", 1) for line in (folder / SUMS).read_text().splitlines())
        approved_states = {Path(name).name: digest for digest, name in listed if name.startswith("state/")}
    elif args.trajectory == "benchmark":
        folder = args.states
        read_folder(folder, "select", trajectory="benchmark", period="validation", snapshot=snapshot)
        if approval["benchmark_sums_sha256"] != sha256_file(folder / SUMS):
            raise ValueError("THE APPROVAL IS FOR OTHER BENCHMARK STATES")
    parts, source = history_source(args, "test" if later is None else fr.LATER, snapshot, frames, later)
    starts = {s: period_bounds(part[0].task, "test")[0] for (s, _), part in parts.items()}
    positions, carried = {}, {}
    for sensor, recipe in parts:
        path = folder / "state" / state_name(sensor, recipe)
        expected = approved_states[path.name] if later is not None or args.trajectory == "causal" else None
        saved = fr.resume(path, identity(args, origin, sensor, recipe), expected)
        season = fr.season_of(tasks.TASKS[sensor].kind, starts[sensor])
        saved = fr.keep_arms(saved, list(report.roles(picks[recipe]).values()))
        ended = period_bounds(tasks.TASKS[sensor], "validation" if later is None else "test")[1]
        position = fr.continue_position(saved, ended, starts[sensor], season)
        carried[state_name(sensor, recipe)] = {"sha256": sha256_file(path), "carried": position.clock is not None}
        positions[sensor, recipe] = dataclasses.replace(
            position, identity={**identity(args, snapshot, sensor, recipe), "continues": sha256_file(path)})
    replayed = replay_all(parts, "test", positions, verify_restart=True)
    out = tables(replayed, args.trajectory)
    week_table = report.weekly(out["scores"])
    if args.trajectory == "benchmark":
        claims = report.claim6(out["scores"], week_table)
    else:
        claims = report.claim6b(out["scores"], week_table, out["issues"], picks, starts,
                                confirmatory=later is not None)
    scope = {"trajectory": args.trajectory, "period": "test" if later is None else fr.LATER,
             "status": "exploratory" if later is None else "confirmatory", "source": source,
             **({} if later is None else later.scope),
             "selection_sha256": approval["selection_sha256"], "picks": picks, "starting_states": carried,
             "restart_checked": sorted(state_name(s, r) for (s, r), one in replayed.items() if one.restart_checked)}
    files = {"issues.csv": out["issues"], "contributions.csv.gz": out["contributions"],
             "trajectory.csv": out["trajectory"], "origin_scores.csv.gz": out["scores"], "weekly.csv": week_table,
             "feedback.csv": report.comparison(out["scores"], week_table, out["issues"], out["contributions"],
                                               out["trajectory"], picks),
             "contrasts.csv": report.contrasts(out["scores"], picks), "claim_components.csv": pd.DataFrame(claims)}
    return scope, files, {}, {state_name(s, r): fr.checkpoint_text(one.position) for (s, r), one in replayed.items()}


# --by-history
def run_by_history(args: argparse.Namespace, snapshot: dict, frames: dict) -> tuple:
    picks, approval, _ = read_selection(args, snapshot)
    wanted = {(r, p) for r in report.HISTORY_RECIPES for p in fr.PERIODS}
    cells, entries, _ = read_sources(args, wanted, frames)
    gammas = {r: fr.parse_arm(picks[r]["online"])[1] for r in set(report.HISTORY_RECIPES.values()) if picks[r]}
    scope = {"trajectory": "benchmark", "status": "descriptive, chooses nothing",
             "runs": [entries[key] for key in sorted(entries)], "selection_sha256": approval["selection_sha256"]}
    return scope, {"by_history.csv": report.by_history(cells, gammas, frames)}, {}, {}


RUN = {"inventory": run_inventory, "generate_causal": run_generate, "select": run_select, "replay": run_replay,
       "by_history": run_by_history}


# Checks the destination first, runs the mode, and writes its folder at the end.
def main(argv: Optional[list[str]] = None) -> Path:
    args = parse(argv)
    logging.basicConfig(level=logging.INFO)
    out = check_season_output(args.out, args.snapshot, *(p for p in (args.results, args.causal, args.selection,
                                                                    args.states, args.previous_snapshot,
                                                                    args.continues) if p is not None))
    if out.exists():
        raise FileExistsError(f"{out} EXISTS; results are never overwritten")
    started, code = datetime.now(timezone.utc), git_state()
    snapshot = fr.snapshot_identity(args.snapshot)
    scope, files, documents, states, *extra = RUN[args.mode](args, snapshot, load_snapshot(args.snapshot))
    finished = datetime.now(timezone.utc)
    run = {"mode": args.mode, "arguments": {k: str(v) for k, v in vars(args).items() if v is not None}, "code": code,
           "versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
           "platform": {"system": platform.platform(), "machine": platform.machine(), "cpus": os.cpu_count()},
           "started_utc": started.strftime("%Y-%m-%dT%H:%M:%S"),
           "runtime_s": round((finished - started).total_seconds(), 3), "rows": {k: len(v) for k, v in files.items()},
           **(extra[0] if extra else {})}
    write(out, {"schema": fr.SCHEMA, "mode": args.mode, "snapshot": snapshot, **scope}, files, documents, states, run)
    print(out)
    return out


if __name__ == "__main__":
    main()
