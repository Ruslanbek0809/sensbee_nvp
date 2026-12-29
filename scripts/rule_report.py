#!/usr/bin/env python3
# The operating rule: which forecast to use for a sensor type, a history length and a forecast window (54 cells).
# - build: fills the table from the October onboarding map. Starts with the lower of yesterday and last value, then
#   tries Chronos-2, its known inputs and its full recipe in this order. A candidate replaces the current pick only if
#   its mean MASE over the type's sensors is lower and the 95 % seven-day block interval of the paired difference lies
#   below zero on at least half of the sensors. The EWC interval is printed next to it and decides nothing.
# - score: scores an approved table, named by its hash, on the January onboarding map.
#
# Both read the pairing from a map folder of scripts/onboarding_report.py and the scores per origin from its runs.
# A changed file, or a missing candidate in build, stops the command before it writes anything.
#
# Usage (from sensbee_nvp/):
#   venv-bench/bin/python scripts/rule_report.py build --map <October map> --results ../../benchmark_data/results \
#       --snapshot <dir> --out ../../benchmark_data/reports
#   venv-bench/bin/python scripts/rule_report.py score --rule <table> --rule-sha256 <hash of its report.json> \
#       --map <January map> --results <runs> --snapshot <dir> --outages <file> --out <reports>

import argparse
import hashlib
import io
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.inference import MIN_DATES, constant_difference, ewc  # noqa: E402
from benchmark.onboarding import DAILY, DAYS, LAST  # noqa: E402
from benchmark.onboarding_inputs import load_inputs  # noqa: E402
from benchmark.report import (  # noqa: E402
    BERLIN, BLOCK_DAYS, BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, block_bootstrap, sensor_groups,
)
from benchmark.snapshot import git_state, sha256_file  # noqa: E402
from benchmark.tasks import REPORT_STEPS, TASKS, read_outages  # noqa: E402

logger = logging.getLogger(__name__)

TYPES = ("weather", "halls")
PLAIN = "chronos2"
LONG_MASK, RECENT_MASK = "mask0_chronos2_t0.3+cal_open", "mask0_chronos2_recent_t0.3"
MIN_COVERAGE = 0.7   # below it the 80 % band is too narrow to show. A label only, it never changes a pick.
SHORT_DAYS = 7       # claim S: the cells below this history length
CELL = ["group", "days", "horizon_steps"]
NEEDS = {
    DAILY: "own history", LAST: "own history", PLAIN: "own history",
    "chronos2+sun": "own history, time of day and sun position (both calculated)",
    "chronos2+stations": "own history, time of day and sun position, past temperatures of neighbouring stations",
    "chronos2+cal_open": "own history, calendar, long-run opening profile from older data",
    LONG_MASK: "own history, calendar, long-run opening profile from older data",
    RECENT_MASK: "own history including the opening hours of its last 28 days",
}


# The five candidates of a cell in their fixed order: (model, history length of the run it is read from).
# The two simple forecasts give the same point forecast at every length, so their 28-day runs stand for all of them.
def candidates(group: str, days: int) -> tuple:
    known, full = {"weather": ("chronos2+sun", "chronos2+stations"),
                   "halls": ("chronos2+cal_open", LONG_MASK if days < 28 else RECENT_MASK)}[group]
    return (DAILY, 28), (LAST, 28), (PLAIN, days), (known, days), (full, days)


# The Berlin calendar day of each origin (origins are naive UTC).
def _dates(origins: pd.Index) -> np.ndarray:
    return np.asarray(pd.DatetimeIndex(origins).tz_localize("UTC").tz_convert(BERLIN).date)


def _too_short(origins: pd.Index) -> str:
    dates = _dates(origins)
    return f"shorter than {MIN_DATES} days" if (max(dates) - min(dates)).days + 1 < MIN_DATES else ""


# Mean of a - b with its seven-day block interval. A note means that the interval can't support a decision.
def interval(a: pd.Series, b: pd.Series) -> tuple[float, float, float, str]:
    note = _too_short(a.index) or ("constant difference" if constant_difference(a.to_numpy(), b.to_numpy()) else "")
    if not note:
        try:
            delta, low, high = block_bootstrap(a - b)
            return delta, low, high, "" if low < high else "equal interval ends"
        except ValueError as exc:
            if "DREW ONLY DAYS WITHOUT ORIGINS" not in str(exc):
                raise
            note = "a draw has no origin"
    return float((a - b).mean()), math.nan, math.nan, note


# Fills one cell. losses[candidate][sensor] holds the paired MASE per origin. Returns the pick, the mean per candidate
# and one trace row per comparison and sensor.
def fill(losses: dict[int, dict[str, pd.Series]]) -> tuple[int, dict[int, float], list[dict]]:
    sensors = sorted(losses[1])
    means = {c: float(np.mean([losses[c][s].mean() for s in sensors])) for c in sorted(losses)}
    needed = math.ceil(len(sensors) / 2)
    pick = 2 if means[2] < means[1] else 1
    trace = []
    for candidate in (3, 4, 5):
        rows = []
        for sensor in sensors:
            a, b = losses[candidate][sensor], losses[pick][sensor]
            delta, low, high, note = interval(a, b)
            cosine = ewc(a, b)
            rows.append({
                "candidate": candidate, "incumbent": pick, "sensor": sensor, "n": len(a),
                "candidate_MASE": a.mean(), "incumbent_MASE": b.mean(), "difference": delta, "ci_low": low,
                "ci_high": high, "interval_note": note, "supports": not note and high < 0, "ci_low_ewc": cosine["low"],
                "ci_high_ewc": cosine["high"], "interval_note_ewc": cosine["note"]})
        lower = means[candidate] < means[pick]
        support = sum(row["supports"] for row in rows)
        replaced = lower and support >= needed
        shared = {"type_candidate_MASE": means[candidate], "type_incumbent_MASE": means[pick], "lower": lower,
                  "n_support": support, "needed": needed, "replaced": replaced,
                  "replaced_ewc": lower and sum(row["ci_high_ewc"] < 0 for row in rows) >= needed}
        trace += [{**row, **shared} for row in rows]
        pick = candidate if replaced else pick
    return pick, means, trace


# Seven-day circular blocks as in block_bootstrap, but with one calendar and one draw for all sensors: from the
# earliest to the latest origin date, empty dates included. weights counts how often a draw contains each date.
class Draws:
    def __init__(self, origins: dict[str, pd.Index]) -> None:
        dates = {sensor: _dates(index) for sensor, index in origins.items()}
        first, last = min(min(d) for d in dates.values()), max(max(d) for d in dates.values())
        self.calendar = pd.date_range(first, last, freq="D").date
        n = len(self.calendar)
        starts = np.random.default_rng(BOOTSTRAP_SEED).integers(
            0, n, size=(BOOTSTRAP_SAMPLES, math.ceil(n / BLOCK_DAYS)))
        days = ((starts[:, :, None] + np.arange(BLOCK_DAYS)) % n).reshape(BOOTSTRAP_SAMPLES, -1)[:, :n]
        self.weights = np.stack([np.bincount(draw, minlength=n) for draw in days])

    # A sensor's mean loss in every draw. NaN where a draw has none of its origins.
    def means(self, losses: pd.Series) -> np.ndarray:
        by_day = losses.groupby(_dates(losses.index))
        sums = self.weights @ by_day.sum().reindex(self.calendar, fill_value=0.0).to_numpy()
        counts = self.weights @ by_day.size().reindex(self.calendar, fill_value=0).to_numpy()
        return np.divide(sums, counts, out=np.full(len(sums), np.nan), where=counts > 0)


# The 95 % interval of an aggregate over the shared draws, or the reason why there is none. Never draws again.
def shared_interval(values: np.ndarray, note: str) -> tuple[float | None, float | None, str]:
    if not note and np.isnan(values).any():
        note = "a draw has no origin of a required sensor"
    if not note:
        low, high = np.quantile(values, [0.025, 0.975])
        if not math.isclose(low, high, rel_tol=1e-9, abs_tol=1e-12):
            return float(low), float(high), ""
        note = "constant difference"
    return None, None, note


# One row per cell, candidate and sensor, and the paired scores per origin of every row without a problem.
# The origins are those the map paired. The map's own mean must come out of the runs again.
def collect(folder: Path, results: Path, snapshot: Path, task_set: str, outages=None) -> tuple[pd.DataFrame, dict, dict]:
    raw, table = (folder / "report.json").read_bytes(), (folder / "map.csv").read_bytes()
    report = json.loads(raw)
    if report["task_set"] != task_set:
        raise ValueError(f"NEED THE {task_set} MAP, NOT {report['task_set']}")
    if hashlib.sha256(table).hexdigest() != report["outputs"]["map.csv"]:
        raise ValueError("MAP HASH MISMATCH")
    cells = pd.read_csv(io.BytesIO(table), float_precision="round_trip")
    models = {model for group in TYPES for days in DAYS for model, _ in candidates(group, days)}
    runs = sorted(run for run, source in report["inputs"].items() if source["model"] in models)
    _, metrics, _, sources = load_inputs([results / run for run in runs], snapshot, task_set, outages)
    for run in runs:
        if sources[run]["hashes"] != report["inputs"][run]["hashes"]:
            raise ValueError(f"RUN {run} DIFFERS FROM THE MAP")

    mapped = {(row.sensor, row.model, row.days, row.horizon_steps): row for row in cells.itertuples()}
    supplied = {key: frame.set_index("origin")
                for key, frame in metrics.groupby(["sensor", "model", "context", "horizon_steps"])}
    if task_set == "january":
        # load_inputs verifies each recipe's roster against the snapshot, including sensors with zero valid origins.
        # A missing map row must not turn an eligible hall into a structural absence.
        sensors = sensor_groups({s: TASKS[s] for source in sources.values() for s in source["counts"]})
    else:
        sensors = {group: sorted(cells.loc[cells.group == group, "sensor"].unique()) for group in TYPES}
    rows, losses = [], {}
    for group, days, h, sensor in ((g, d, h, s) for g in TYPES for d in DAYS for h in REPORT_STEPS
                                   for s in sensors.get(g, [])):
        paired = report["pairing"].get(sensor, {}).get("paired", [])
        for number, (model, source_days) in enumerate(candidates(group, days), 1):
            entry = mapped.get((sensor, model, source_days, h))
            frame = supplied.get((sensor, model, f"{source_days}d", h))
            problem, mean = "", math.nan
            if entry is None or frame is None or not paired:
                problem = "no run or no common origins"
            else:
                own = frame.reindex(pd.DatetimeIndex(paired))
                if own.status.isna().any():
                    problem = "origins missing"
                elif (own.status == "failed").any() or own.MASE.isna().any():
                    problem = "failed forecast or undefined score"
                else:
                    mean = own.MASE.mean()
                    losses[group, days, h, number, sensor] = own.MASE
                if not np.isclose(mean, entry.MASE, rtol=1e-12, atol=0, equal_nan=True):
                    raise ValueError(f"MAP DOES NOT MATCH ITS RUNS: {sensor} {model} {source_days}d")
            rows.append({
                "group": group, "days": days, "horizon_steps": h, "sensor": sensor, "candidate": number,
                "model": model, "source_days": source_days, "run_id": entry.run_id if entry else "",
                "n": len(paired), "origins_sha256": hashlib.sha256(json.dumps(paired).encode()).hexdigest(),
                "MASE": mean, "COV80": entry.COV80 if entry else math.nan,
                "n_fallback": entry.n_fallback if entry else 0, "problem": problem})
    inputs = {"map.csv": hashlib.sha256(table).hexdigest(), "map report.json": hashlib.sha256(raw).hexdigest(),
              "runs": {run: sources[run]["hashes"] for run in runs}}
    return pd.DataFrame(rows), losses, inputs


# The table with its label per cell, and the trace of all comparisons. Every sensor and candidate must be complete.
def build(rows: pd.DataFrame, losses: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    expected = sensor_groups(TASKS)
    if any(sorted(rows.loc[rows.group == group, "sensor"].unique()) != expected[group] for group in TYPES):
        raise ValueError("THE MAP LACKS OCTOBER SENSORS")
    broken = rows[rows.problem != ""]
    if len(broken):
        first = broken.iloc[0]
        raise ValueError(f"INCOMPLETE: {len(broken)} ROWS, FIRST {first.sensor} {first.model} "
                         f"{first.source_days}d ({first.problem})")
    table, trace = [], []
    for (group, days, h), part in rows.groupby(CELL, sort=False):
        pick, means, comparisons = fill({c: {s: losses[group, days, h, c, s] for s in part.sensor.unique()}
                                         for c in part.candidate.unique()})
        names = [model for model, _ in candidates(group, days)]
        coverage = part.loc[part.candidate == pick, "COV80"]
        if pick < 3:
            label = "point forecast only, no band"
        elif coverage.isna().any():
            raise ValueError(f"INCOMPLETE: NO COVERAGE FOR {group} {names[pick - 1]} {days}d")
        elif coverage.mean() < MIN_COVERAGE:
            label = "point forecast only, band too narrow"
        else:
            label = "point forecast and band"
        cell = {"group": group, "days": days, "horizon_steps": h}
        table.append({
            **cell, "pick": pick, "model": names[pick - 1], "MASE": means[pick],
            **dict(zip(("yesterday", "last_value", "plain", "known_inputs", "full_recipe"), means.values())),
            "coverage": coverage.mean() if pick > 2 else math.nan,
            "lowest_coverage": coverage.min() if pick > 2 else math.nan, "forecast": label,
            "needs": NEEDS[names[pick - 1]], "n_sensors": part.sensor.nunique(),
            "n_origins": int(part.loc[part.candidate == 1, "n"].sum())})
        trace += [{**cell, **row, "candidate_model": names[row["candidate"] - 1],
                   "incumbent_model": names[row["incumbent"] - 1]} for row in comparisons]
    return pd.DataFrame(table), pd.DataFrame(trace)


# Mean MASE of one candidate per cell over the given sensors. NaN unless every sensor has a score.
def _type_means(rows: pd.DataFrame, cell: tuple) -> dict[int, float]:
    part = rows[(rows.group == cell[0]) & (rows.days == cell[1]) & (rows.horizon_steps == cell[2])]
    return {c: p.MASE.mean(skipna=False) for c, p in part.groupby("candidate")}


# Scores the table on another period. Every cell counts the same, every sensor counts the same within its type.
# A type with one hall is scored and named. Any other gap leaves the affected totals and claim S incomplete.
def score(rule: pd.DataFrame, october: pd.DataFrame, rows: pd.DataFrame, losses: dict) -> tuple:
    present = {group: sorted(rows.loc[rows.group == group, "sensor"].unique()) for group in TYPES}
    absent = sorted(set(october.sensor) - set(rows.sensor))
    allowed = len(present["halls"]) > 0 and all(TASKS[s].kind == "visitors" for s in absent)
    october = october[october.sensor.isin(rows.sensor)]
    # Each sensor has one paired calendar across all candidates and cells. Only the totals require both types.
    origins = {key[-1]: series.index for key, series in losses.items()}
    draws = Draws(origins) if origins else None
    short = {s: f"{s}: {note}" for s, index in origins.items() if (note := _too_short(index))}
    group_notes = {g: "; ".join(short[s] for s in sensors if s in short) for g, sensors in present.items()}
    total_note = "; ".join(sorted(short.values()))
    cells, drawn = [], {}
    for entry in rule.itertuples():
        cell = (entry.group, entry.days, entry.horizon_steps)
        means = {**dict.fromkeys(range(1, 6), math.nan), **_type_means(rows, cell)}
        before = {**dict.fromkeys(range(1, 6), math.nan), **_type_means(october, cell)}
        for c in (c for c in means if math.isfinite(means[c])):
            drawn[cell, c] = np.mean([draws.means(losses[*cell, c, s]) for s in present[entry.group]], axis=0)
        pick, names = entry.pick, [model for model, _ in candidates(entry.group, entry.days)]
        row = {**dict(zip(CELL, cell)), "pick": pick, "model": entry.model, "MASE": means[pick],
               PLAIN: means[3], DAILY: means[1], "october_MASE": before[pick], f"october_{PLAIN}": before[3],
               f"october_{DAILY}": before[1], "best_model": "", "best_MASE": math.nan, "regret": math.nan,
               "ci_low": None, "ci_high": None, "interval_note": "", "judgement": "unavailable"}
        picked = rows[(rows.group == cell[0]) & (rows.days == cell[1]) & (rows.horizon_steps == cell[2])
                      & (rows.candidate == pick)]
        row["coverage"] = picked.COV80.mean(skipna=False) if pick > 2 else math.nan
        if all(map(math.isfinite, means.values())):
            best = min(means, key=means.get)   # the first of equal means, so ties follow the candidate order
            row.update(best_model=names[best - 1], best_MASE=means[best], regret=means[pick] - means[best])
            if means[pick] == means[best]:
                row["judgement"] = "best"
            else:
                low, high, note = shared_interval(drawn[cell, pick] - drawn[cell, best], group_notes[entry.group])
                row.update(ci_low=low, ci_high=high, interval_note=note)
                if not note:
                    row["judgement"] = "compatible" if low <= 0 <= high else "worse than the best"
        cells.append(row)
    cells = pd.DataFrame(cells)

    subsets = {"all": cells.days > 0, f"below {SHORT_DAYS} days": cells.days < SHORT_DAYS}
    totals = []
    for baseline, number in ((PLAIN, 3), (DAILY, 1)):
        for name, chosen in subsets.items():
            part = cells[chosen]
            usable = part[part[["MASE", baseline]].notna().all(axis=1)]
            complete = len(usable) == len(part)
            row = {"baseline": baseline, "cells": name, "n_cells": len(part), "n_scorable": len(usable)}
            partial = usable.MASE.mean() - usable[baseline].mean()
            low, high, note = None, None, "incomplete"
            if complete:
                gaps = [drawn[(c.group, c.days, c.horizon_steps), c.pick]
                        - drawn[(c.group, c.days, c.horizon_steps), number] for c in usable.itertuples()]
                low, high, note = shared_interval(np.mean(gaps, axis=0), total_note)
            before = part[f"october_{baseline}"].mean() - part.october_MASE.mean()
            totals.append({
                **row, "rule_MASE": part.MASE.mean() if complete else math.nan,
                "baseline_MASE": part[baseline].mean() if complete else math.nan,
                "difference": partial if complete else math.nan, "ci_low": low, "ci_high": high,
                "interval_note": note, "partial_difference": partial,
                "october_advantage": before if complete else math.nan,
                "january_advantage": -partial if complete else math.nan,
                "selection_optimism": before + partial if complete else math.nan})
    totals = pd.DataFrame(totals)

    plain = totals[totals.baseline == PLAIN].set_index("cells")
    whole, few = subsets
    complete = allowed and bool((totals.n_scorable == totals.n_cells).all())
    claim = {whole: bool(plain.rule_MASE[whole] <= plain.baseline_MASE[whole]) if complete else None,
             few: bool(plain.rule_MASE[few] < plain.baseline_MASE[few]) if complete else None}
    claim["verdict"] = ("not confirmed (incomplete)" if not complete else
                        "confirmed" if claim[whole] and claim[few] else "not confirmed")
    claim["note"] = f"without {', '.join(absent)}" if absent else ""
    count = cells.judgement.value_counts()
    best, compatible, unknown = (int(count.get(k, 0)) for k in ("best", "compatible", "unavailable"))
    findings = {
        "claim_S": claim,
        "regret": {name: cells.regret[chosen].mean() if cells.regret[chosen].notna().all() else None
                   for name, chosen in subsets.items()},
        "share": {"best": best, "compatible": compatible, "unavailable": unknown,
                  "low": (best + compatible) / len(cells), "high": (best + compatible + unknown) / len(cells)}}
    return cells, totals, findings


# The table as two grids, then every candidate that was lower but didn't replace the pick, with its intervals.
def rule_summary(rule: pd.DataFrame, trace: pd.DataFrame) -> str:
    lines = [
        "# Operating rule from the October onboarding map", "",
        "Exploratory October test scores, used for this table only. The rule aims at accuracy. It is no cost rule.",
        "Every cell comes from established sensors with at least 28 days of data. Only the input was shortened.",
        "Coverage is the raw 80 % band, averaged equally over the sensors, open slots only for halls.",
        f"Below {MIN_COVERAGE:.0%} the band counts as too narrow (*). Yesterday and last value have no band (–).", ""]
    for group, part in rule.groupby("group", sort=False):
        lines += [f"## {group}", "", "| Days | First hour | First 6 h | First 24 h |", "|---:|---|---|---|"]
        for days, line in part.groupby("days"):
            entries = [f"{c.model} · {c.MASE:.3f} · " + (
                "–" if c.pick < 3 else f"{c.coverage:.1%}" + ("*" if c.coverage < MIN_COVERAGE else ""))
                for c in line.itertuples()]
            lines.append(f"| {days} | " + " | ".join(entries) + " |")
        lines += ["", *(f"- {model}: {NEEDS[model]}" for model in sorted(part.model.unique())), ""]
    lines += ["## Lower on average, but not taken", "",
              "| Cell | Candidate | Kept | Sensor | Difference [95 % block interval] | EWC interval | Clear sensors |",
              "|---|---|---|---|---|---|---|"]
    for row in trace[trace.lower & ~trace.replaced].itertuples():
        lines.append(
            f"| {row.group} {row.days} d, {row.horizon_steps // 4} h | {row.candidate_model} | {row.incumbent_model} | "
            f"{row.sensor} | {row.difference:+.4f} [{row.ci_low:+.4f}, {row.ci_high:+.4f}] {row.interval_note} | "
            f"[{row.ci_low_ewc:+.4f}, {row.ci_high_ewc:+.4f}] {row.interval_note_ewc} | {row.n_support}, needs {row.needed} |")
    other = trace[trace.replaced != trace.replaced_ewc].drop_duplicates([*CELL, "candidate"])
    lines += ["", f"EWC would have decided {len(other)} of {len(trace.drop_duplicates([*CELL, 'candidate']))} "
              "comparisons differently. It has no effect on the table.", ""]
    lines += [f"- {row.group} {row.days} d, {row.horizon_steps // 4} h: {row.candidate_model} against "
              f"{row.incumbent_model}, {'taken' if row.replaced else 'not taken'}" for row in other.itertuples()]
    return "\n".join(lines) + "\n"


# The verdict, the totals and what they can't show.
def score_summary(totals: pd.DataFrame, findings: dict) -> str:
    claim, share = findings["claim_S"], findings["share"]
    lines = [
        "# Operating rule scored on the later period", "", f"Claim S: {claim['verdict']}. {claim['note']}".rstrip(), "",
        "| Against | Cells | Scorable | Rule minus baseline [95 % interval] | Selection optimism |", "|---|---|---|---|---|"]
    for row in totals.itertuples():
        limits = f"[{row.ci_low:+.4f}, {row.ci_high:+.4f}]" if not row.interval_note else f"unavailable: {row.interval_note}"
        lines.append(f"| {row.baseline} | {row.cells} | {row.n_scorable} of {row.n_cells} | "
                     f"{row.difference:+.4f} {limits} | {row.selection_optimism:+.4f} |")
    lines += [
        "", f"Mean regret: {findings['regret']}. The best candidate is chosen on the same scores, so regret is never negative.",
        f"The pick is best in {share['best']} cells and compatible with the best in {share['compatible']}. "
        f"Share between {share['low']:.1%} and {share['high']:.1%}, {share['unavailable']} cells without a judgement.",
        "Compatible means that the interval includes zero, not that both are equally good.",
        "Selection optimism is the rule's October advantage minus its advantage here, on the same sensors. "
        "It can't separate chance in October from a change of season."]
    return "\n".join(lines) + "\n"


# Writes a new folder. Its report.json binds every other file by hash and holds no run time, so a repeat is identical.
def write(out: Path, kind: str, tables: dict[str, pd.DataFrame], summary: str, record: dict) -> Path:
    folder = out / datetime.now(timezone.utc).strftime(f"%Y-%m-%dT%H%M%S%fZ_{kind}")
    folder.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    (folder / "summary.md").write_text(summary, encoding="utf-8")
    payload = {
        "version": 1, "kind": kind, "code": git_state(), **record,
        "candidates": {group: {str(days): candidates(group, days) for days in DAYS} for group in TYPES},
        "bootstrap": {"block_days": BLOCK_DAYS, "samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED, "level": 0.95},
        "min_coverage": MIN_COVERAGE, "outputs": {f.name: sha256_file(f) for f in sorted(folder.iterdir())}}
    (folder / "report.json").write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")
    logger.info("WROTE %s TO %s", kind.upper(), folder)
    return folder


# The approved table and its October rows, exactly as they were written.
def read_rule(folder: Path, digest: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = (folder / "report.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("NOT THE APPROVED RULE")
    files = {name: (folder / name).read_bytes() for name in ("rule.csv", "sources.csv")}
    outputs = json.loads(raw)["outputs"]
    if any(hashlib.sha256(data).hexdigest() != outputs[name] for name, data in files.items()):
        raise ValueError("RULE FILES CHANGED")
    return tuple(pd.read_csv(io.BytesIO(data), float_precision="round_trip") for data in files.values())


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the operating rule from October, or score it on January.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("build", "score"):
        command = commands.add_parser(name)
        for option in ("map", "results", "snapshot", "out"):
            command.add_argument(f"--{option}", type=Path, required=True)
    later = commands.choices["score"]
    later.add_argument("--rule", type=Path, required=True, help="the folder written by build")
    later.add_argument("--rule-sha256", required=True, help="the approved hash of its report.json")
    later.add_argument("--outages", type=Path, required=True, help="the outage file of the January runs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.command == "build":
        rows, losses, inputs = collect(args.map, args.results, args.snapshot, "october")
        rule, trace = build(rows, losses)
        print(write(args.out, "rule", {"rule": rule, "trace": trace, "sources": rows}, rule_summary(rule, trace),
                    {"task_set": "october", "inputs": inputs}))
        return
    rule, october = read_rule(args.rule, args.rule_sha256)
    outages = read_outages(args.outages)
    rows, losses, inputs = collect(args.map, args.results, args.snapshot, "january", outages)
    cells, totals, findings = score(rule, october, rows, losses)
    print(write(args.out, "rule_score", {"cells": cells, "totals": totals, "sources": rows},
                score_summary(totals, findings),
                {"task_set": "january", "inputs": inputs, "rule_sha256": args.rule_sha256,
                 "outages_sha256": outages.sha256, **findings}))


if __name__ == "__main__":
    main()
