#!/usr/bin/env python3
# Simulate scheduled reads of stored 28-day forecasts. The benchmark calendar uses future completeness.
# A reference at issue time does not measure a fresh forecast at an intervening reader time.
import argparse
import hashlib
import io
import json
import logging
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark import tasks  # noqa: E402
from benchmark.inference import MIN_DATES  # noqa: E402
from benchmark.onboarding_inputs import load_inputs  # noqa: E402
from benchmark.report import (  # noqa: E402
    BERLIN, BLOCK_DAYS, BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, OPEN_THRESHOLD, open_slots, sensor_groups,
)
from benchmark.snapshot import git_state, sha256_file  # noqa: E402
from scripts.rule_report import Draws  # noqa: E402

logger = logging.getLogger(__name__)
MODELS = ("chronos2", "ag_snaive96")
GRID = {4: (6, 12, 18, 24), 24: (6, 12, 18)}
# SHA-256 of compact sorted JSON mapping each of the four source filenames to its SHA-256.
OCTOBER = {
    "2026-10-13T104630Z_chronos2": "5f8dcc0908eb4521fb12feb2bb3aed885ca8933fc3450969e50f1c1b24098fe8",
    "2026-10-05T232134Z_ag_snaive96": "e4fdf9d9193801591a7365def4f68de116b330077ec8ae80074107250307a425",
}


# Rows follow all scheduled candidates, including gaps. Columns are stored steps 1 through 96.
@dataclass
class Issues:
    status: np.ndarray
    scale: np.ndarray
    y: np.ndarray
    low: np.ndarray
    median: np.ndarray
    high: np.ndarray


# Start with the unfiltered grid. Keep the actual reason in the status slot of each skipped issue.
def _align(origins: pd.DatetimeIndex, reasons: pd.Series, metrics: pd.DataFrame, steps: pd.DataFrame) -> Issues:
    index = pd.MultiIndex.from_product([origins, range(1, tasks.HORIZON + 1)])
    wide = steps.set_index(["origin", "step"]).reindex(index)
    prefix = metrics[metrics.horizon_steps == 4].set_index("origin").reindex(origins)
    status = prefix.status.fillna(reasons.reindex(origins))
    return Issues(status.to_numpy(), prefix.scale.to_numpy(),
                  *(wide[key].to_numpy(dtype=float).reshape(len(origins), tasks.HORIZON)
                    for key in ("y", "q0.1", "q0.5", "q0.9")))


# Validate each entire run on its own validity grid before selecting any 28-day forecasts.
def read_inputs(runs: list[Path], snapshot: Path, task_set: str, outages: Path | None) -> tuple[dict, dict]:
    inventory = tasks.read_outages(outages) if task_set == "january" else outages
    roster, notes = tasks.task_set(task_set, snapshot, inventory)
    records, metrics, steps, sources = load_inputs(runs, snapshot, task_set, inventory)
    if len(runs) != 2 or set(records) != set(MODELS) or any(28 not in r["context_days"] for r in records.values()):
        raise ValueError("REQUIRE ONE 28D RUN EACH FOR CHRONOS2 AND AG_SNAIVE96")
    calendars = {}
    for run in runs:
        source = sources[run.name]
        hashes = source["hashes"]
        digest = hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if task_set == "october" and OCTOBER.get(run.name) != digest:
            raise ValueError(f"OCTOBER SOURCE DOES NOT MATCH: {run.name}")
        raw = (run / "origins.csv").read_bytes()
        if hashlib.sha256(raw).hexdigest() != hashes["origins.csv"]:
            raise ValueError("ORIGIN FILE CHANGED")
        frame = pd.read_csv(io.BytesIO(raw), parse_dates=["origin"])
        calendars[source["model"]] = frame.set_index(["sensor", "origin"])
    metrics = metrics[metrics.context == "28d"]
    steps = steps[steps.context == "28d"]
    slots = open_slots(snapshot, roster, metrics[["sensor", "origin"]].drop_duplicates())
    inputs = {}
    groups = sensor_groups(roster)
    for sensor in groups["main"]:
        task = roster[sensor]
        origins = tasks.candidate_origins(task, "test")
        pair = {}
        for model in MODELS:
            selected = metrics[(metrics.sensor == sensor) & (metrics.model == model)]
            rows = steps[(steps.sensor == sensor) & (steps.model == model)]
            pair[model] = _align(origins, calendars[model].loc[sensor].reason, selected, rows)
        opened = np.ones_like(pair[MODELS[0]].y, dtype=bool)
        if task.kind == "visitors":
            hall = slots[slots.sensor == sensor].set_index(["origin", "step"])
            grid = pd.MultiIndex.from_product([origins, range(1, tasks.HORIZON + 1)])
            expected = grid[grid.get_level_values(0).isin(metrics.loc[metrics.sensor == sensor, "origin"])]
            if not hall.index.sort_values().equals(expected) or hall.open.isna().any():
                raise ValueError(f"INCOMPLETE OPEN SLOTS FOR {sensor}")
            opened = hall.open.reindex(grid, fill_value=False).to_numpy(dtype=bool).reshape(opened.shape)
        inputs[sensor] = (origins, tasks.period_bounds(task, "test")[1], pair, opened)
    record = {"sources": sources, "task_set": task_set, "notes": notes,
              "groups": {k: groups[k] for k in ("weather", "halls") if k in groups},
              "tasks": {s: asdict(roster[s]) for s in inputs}}
    return inputs, record


# Each array in counts and means starts with the whole policy, followed by every requested age.
@dataclass
class Phase:
    origins: pd.DatetimeIndex
    counts: dict[str, np.ndarray]
    means: dict[str, np.ndarray]
    losses: dict[str, np.ndarray]

    # Keep whole issues together in the resamples, including their different numbers of answered requests.
    @property
    def difference(self) -> pd.DataFrame:
        return pd.DataFrame(self.losses[MODELS[0]] - self.losses[MODELS[1]], index=self.origins)


# Denominator zero has no replacement. This also handles unsupported phase rates and references.
def _ratio(values: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(values, denominator, where=np.isfinite(denominator) & (denominator > 0),
                     out=np.full(values.shape, np.nan))


# Total over all issue-age pairs, then one total per age.
def _totals(values: np.ndarray) -> np.ndarray:
    return np.r_[values.sum(), values.sum(axis=0)]


# Phase p is a stride on the scheduled grid, never on the subset with forecasts.
def phase(origins: pd.DatetimeIndex, end: pd.Timestamp, pair: dict[str, Issues], opened: np.ndarray,
          h: int, refresh: int, p: int) -> Phase:
    take = slice(p, None, refresh // 6)
    origins = origins[take]
    ages = np.arange(4 * refresh)
    remaining = ((end - origins) // tasks.STEP).to_numpy()[:, None]
    observable = ages + h <= remaining
    fits = ages + h <= tasks.HORIZON

    # Stored step one is column zero. Pad only to keep the unavailable tail in the ledger.
    def windows(values: np.ndarray) -> np.ndarray:
        extra = max(0, len(ages) + h - 1 - tasks.HORIZON)
        padded = np.pad(values[take], ((0, 0), (0, extra)))
        return np.lib.stride_tricks.sliding_window_view(padded, h, axis=1)[:, :len(ages)]

    # Issue counts appear once, on the policy row.
    def issues(n: int) -> np.ndarray:
        return np.r_[n, np.full(len(ages), np.nan)]

    counts = {"scheduled_issues": issues(len(origins)), "scheduled_requests": _totals(np.ones_like(observable)),
              "censored": _totals(~observable), "observable_requests": _totals(observable)}
    means, losses, covered = {}, {}, {}
    paired_available = observable & fits
    outcomes = np.ones_like(observable)
    open_windows = windows(opened)
    comparable = np.ones(len(origins), dtype=bool)
    for model in MODELS:
        run = pair[model]
        status = run.status[take]
        usable = np.isin(status, ("ok", "fallback"))
        failed = status == "failed"
        skipped = ~(usable | failed)
        comparable &= ~skipped
        available = observable & usable[:, None] & fits
        unavailable = observable & usable[:, None] & ~fits
        scale = run.scale[take, None]
        invalid = ~np.isfinite(scale) | (scale <= 0)
        truth, point = windows(run.y), windows(run.median)
        missing = ~np.isfinite(truth).all(axis=2)
        paired_available &= available
        outcomes &= ~missing
        low, high = windows(run.low), windows(run.high)
        covered[model] = ((low <= truth) & (truth <= high) & open_windows).sum(axis=2)
        errors = np.abs(point - truth).mean(axis=2)
        losses[model] = _ratio(errors, scale)
        a, u = _totals(available), _totals(unavailable)
        counts.update({model + "_" + key: val for key, val in {
            "eligible_issues": issues((~skipped).sum()), "skipped_issues": issues(skipped.sum()),
            "failed_issues": issues(failed.sum()), "fallback_issues": issues((status == "fallback").sum()),
            "skipped": _totals(observable & skipped[:, None]), "failed": _totals(observable & failed[:, None]),
            "unavailable": u, "available": a, "usable_requests": a + u,
            "missing_outcome": _totals(available & missing),
            "invalid_scale": _totals(available & invalid), "both": _totals(available & missing & invalid),
        }.items()})
        for reason in ("excluded", "short_history", "recent_gap", "target_gap", "low_coverage"):
            counts[f"{model}_skipped_{reason}"] = _totals(observable & (status == reason)[:, None])
        means[model + "_availability"] = _ratio(a, counts["observable_requests"])
        means[model + "_given_issue"] = _ratio(a, a + u)
        for label, values in (("q10", low), ("median", point)):
            means[f"{model}_negative_{label}"] = _ratio(_totals((values < 0).sum(axis=2) * available), h * a)

    left, right = (pair[m] for m in MODELS)
    for label, x, y in (("TARGET", left.y, right.y), ("SCALE", left.scale, right.scale)):
        if not np.array_equal(x[take][comparable], y[take][comparable], equal_nan=True):
            raise ValueError(f"{label} MISMATCH BETWEEN MODELS")

    # Coverage needs the outcome but no MASE scale. Point errors include closed slots.
    counts["paired_available"] = _totals(paired_available)
    paired = paired_available & outcomes
    counts["coverage_steps"] = _totals(open_windows.sum(axis=2) * paired)
    valid = paired & np.isfinite(losses[MODELS[0]]) & np.isfinite(losses[MODELS[1]])
    counts["paired_scored"] = _totals(valid)
    contributing = np.column_stack([valid.any(axis=1), valid])
    counts["contributing_issues"] = contributing.sum(axis=0)
    for model in MODELS:
        means[model + "_cov80"] = _ratio(_totals(covered[model] * paired), counts["coverage_steps"])
        losses[model] = np.where(valid, losses[model], np.nan)
        means[model + "_partial_error"] = _ratio(_totals(np.where(valid, losses[model], 0)), counts["paired_scored"])
        # One prefix per contributing issue, even if it supplies many requests in the policy mean.
        prefix = losses[model][:, :1]
        counts[model + "_reference_issues"] = (contributing & np.isfinite(prefix)).sum(axis=0)
        means[model + "_reference"] = _ratio(np.where(contributing, prefix, 0).sum(axis=0),
                                              counts["contributing_issues"])
    return Phase(origins, counts, means, losses)


# Maximal strictly favorable sequences. Missing scores and ties split runs.
def ranges(own: np.ndarray, yesterday: np.ndarray) -> tuple:
    wins = np.flatnonzero(np.isfinite(own) & np.isfinite(yesterday) & (own < yesterday))
    if not len(wins):
        return None, None, "", ""
    runs = np.split(wins, np.flatnonzero(np.diff(wins) != 1) + 1)
    initial = int(runs.pop(0)[-1]) if wins[0] == 0 else None
    later = ",".join(f"{r[0]}-{r[-1]}" for r in runs if len(r) > 1)
    isolated = ",".join(str(r[0]) for r in runs if len(r) == 1)
    return int(wins[-1]), initial, later, isolated


# One contiguous group of k phases per sensor. Never fill gaps by averaging only surviving phases.
def summarize(parts: list[Phase], sensors: int) -> pd.DataFrame:
    counts = {key: np.sum([p.counts[key] for p in parts], axis=0) for key in parts[0].counts}
    means = {}
    for key in parts[0].means:
        values = np.stack([p.means[key] for p in parts]).reshape(sensors, -1, len(counts["paired_scored"]))
        means[key] = values.mean(axis=1).mean(axis=0)
    support = np.stack([p.counts["paired_scored"] > 0 for p in parts])
    supported = support.reshape(sensors, -1, support.shape[1]).all(axis=1)
    failed = sum(counts[m + "_failed"] for m in MODELS) > 0
    invalid = sum(counts[m + "_invalid_scale"] for m in MODELS) > 0
    complete = supported.all(axis=0) & ~failed & ~invalid
    for model in MODELS:
        score = np.where(complete, means[model + "_partial_error"], np.nan)
        means[model + "_error"] = score
        means[model + "_reference"] = np.where(complete, means[model + "_reference"], np.nan)
        means[model + "_ratio"] = _ratio(score, means[model + "_reference"])
        means[model + "_availability_complete"] = np.isfinite(means[model + "_availability"])
        means[model + "_given_issue_complete"] = np.isfinite(means[model + "_given_issue"])
    # Closed phases leave coverage undefined. After a failure a finite value covers the surviving issues only.
    means["cov80_complete"] = np.isfinite([means[m + "_cov80"] for m in MODELS]).all(axis=0) & ~failed
    own, yesterday = (means[m + "_error"] for m in MODELS)
    comparison = np.select([~complete, own < yesterday, own > yesterday],
                           ["unscorable", "lower", "higher"], default="tie")
    rows = pd.DataFrame({
        **counts, **means, "required_phases": len(parts), "supported_phases": support.sum(axis=0),
        "required_sensors": sensors, "supported_sensors": supported.sum(axis=0), "accuracy_complete": complete,
        "accuracy_note": np.select([failed, invalid, ~complete], ["failed issue", "invalid scale", "missing support"],
                                   default=""),
        "difference": own - yesterday, "comparison": comparison, **_intervals(parts, complete),
    }, index=pd.RangeIndex(-1, len(own) - 1, name="age_steps"))
    maximum, initial, later, isolated = ranges(own[1:], yesterday[1:])
    for name, value in (("largest_lower_age", maximum), ("initial_lower_end", initial),
                        ("later_lower_ranges", later), ("isolated_lower_ages", isolated)):
        rows[name] = pd.Series({-1: value}, dtype="string" if isinstance(value, str) else "Int64")
    return rows


# Daily sums and counts keep every request of an issue together. Column zero combines all ages.
def _daily(part: Phase) -> tuple[pd.DataFrame, pd.DataFrame]:
    delta = part.difference
    dates = part.origins.tz_localize("UTC").tz_convert(BERLIN).date
    grouped = delta.groupby(dates)
    sums, counts = grouped.sum(), grouped.count()
    for frame in (sums, counts):
        frame.insert(0, -1, frame.sum(axis=1))
    return sums, counts


# Use the same calendar multiplicities for all required sensor-phases. No redraw of an empty phase.
def _intervals(parts: list[Phase], complete: np.ndarray) -> dict:
    result = {}
    for days in (BLOCK_DAYS, 1):
        result[f"low_block{days}"] = np.full(len(complete), np.nan)
        result[f"high_block{days}"] = np.full(len(complete), np.nan)
        result[f"note_block{days}"] = np.where(complete, "short calendar", "missing support").astype(object)
    if not complete.any():
        return result
    supported = {str(i): p.origins[np.isfinite(p.losses[MODELS[0]]).any(axis=1)] for i, p in enumerate(parts)}
    dates = [d.tz_localize("UTC").tz_convert(BERLIN).date for d in supported.values()]
    if any((d[-1] - d[0]).days + 1 < MIN_DATES for d in dates):
        return result
    draws = Draws(supported)
    n = len(draws.calendar)
    single = np.random.default_rng(BOOTSTRAP_SEED).integers(0, n, size=(BOOTSTRAP_SAMPLES, n))
    singles = np.stack([np.bincount(sample, minlength=n) for sample in single])
    daily = []
    sufficient = complete.copy()
    for part in parts:
        sums, counts = _daily(part)
        values, numbers = (frame.reindex(draws.calendar, fill_value=0).to_numpy(float) for frame in (sums, counts))
        present = numbers > 0
        span = n - np.argmax(present, axis=0) - np.argmax(present[::-1], axis=0)
        sufficient &= span >= MIN_DATES
        daily.append((values, numbers))
    for days, weights in ((BLOCK_DAYS, draws.weights), (1, singles)):
        weights = weights.astype(float)
        differences = np.zeros((BOOTSTRAP_SAMPLES, len(complete)))
        for values, numbers in daily:
            differences += _ratio(weights @ values, weights @ numbers)
        differences /= len(parts)
        low, high = np.quantile(differences, [0.025, 0.975], axis=0)
        finite = np.isfinite(differences).all(axis=0)
        constant = np.isclose(low, high, rtol=1e-9, atol=1e-12)
        valid = sufficient & finite & ~constant
        note = result[f"note_block{days}"]
        note[sufficient & ~finite] = "empty draw"
        note[sufficient & finite & constant] = "constant difference"
        note[valid] = ""
        result[f"low_block{days}"][valid] = low[valid]
        result[f"high_block{days}"][valid] = high[valid]
    return result


# Each level uses exactly the same planned positions, including unscorable ages and empty phases.
def table(inputs: dict, record: dict) -> pd.DataFrame:
    frames = []
    for group, sensors in record["groups"].items():
        for h, periods in GRID.items():
            for refresh in periods:
                all_parts = []
                for sensor in sensors:
                    parts = [phase(*inputs[sensor], h, refresh, p) for p in range(refresh // 6)]
                    all_parts.extend(parts)
                    for p, part in enumerate(parts):
                        frames.append(summarize([part], 1).assign(
                            group=group, level="phase", sensor=sensor, offset_hours=p * 6,
                            refresh_hours=refresh, horizon_steps=h))
                    frames.append(summarize(parts, 1).assign(
                        group=group, level="sensor", sensor=sensor, refresh_hours=refresh, horizon_steps=h))
                frames.append(summarize(all_parts, len(sensors)).assign(
                    group=group, level="type", refresh_hours=refresh, horizon_steps=h))
    rows = pd.concat(frames).reset_index()
    rows["row"] = np.where(rows.age_steps == -1, "policy", "age")
    rows["age_steps"] = rows.age_steps.mask(rows.age_steps == -1).astype("Int64")
    rows["offset_hours"] = rows.offset_hours.astype("Int64")
    rows["task_set"] = record["task_set"]
    rows["period"] = "test"
    keys = ["task_set", "period", "group", "level", "sensor", "horizon_steps", "refresh_hours", "offset_hours",
            "row", "age_steps"]
    return rows[keys + [key for key in rows if key not in keys]]


# Distinguish the deterministic analysis conditions from runtime logs outside the report.
def write(out: Path, rows: pd.DataFrame, record: dict) -> None:
    out.mkdir(parents=True, exist_ok=False)
    rows.to_csv(out / "refresh.csv", index=False, na_rep="NA")
    conditions = {
        **record, "code": git_state(), "refresh_sha256": sha256_file(out / "refresh.csv"),
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "system": platform.platform(), "machine": platform.machine()},
        "period": "test", "context_days": 28, "step_minutes": tasks.BUCKET_MINUTES,
        "refresh_hours_by_horizon_steps": GRID, "origin_freq": tasks.ORIGIN_FREQ,
        "bootstrap": {"block_days": [BLOCK_DAYS, 1], "seed": BOOTSTRAP_SEED, "samples": BOOTSTRAP_SAMPLES,
                      "level": 0.95, "day": "Berlin issue date", "minimum_dates": MIN_DATES},
        "open_threshold": OPEN_THRESHOLD,
        "schedule": "UTC harness candidates before filtering. Every offset. Ages 0 through 4R-1. No older issue.",
        "availability": "Complete answers / observable requests including skips and failures. Censor past test end.",
        "given_issue": "Complete answers / usable requests (complete answers + horizon-unavailable requests).",
        "error": "Paired mean absolute median error on requested steps / original issue scale. Closed slots count.",
        "weighting": "Mean in phase, then equal phases per sensor and equal sensors per type. Require full support.",
        "support": "At type level count sensor-phase pairs. Partial errors cannot support a comparison.",
        "both": "Answerable requests with both missing outcomes and invalid scales.",
        "negative_shares": "Raw negative quantiles / all available requested step exposures per model.",
        "reference": "Age zero once per contributing issue. Ratio of means only for a positive reference.",
        "coverage": "Paired complete outcomes. Halls use open steps of the original issue only. "
                    "Incomplete if a required phase has no such step (undefined) or a required issue failed (partial).",
        "comparison": "Chronos-2 minus yesterday. Strictly lower at measured ages. Intervals are descriptive.",
        "limits": "Benchmark eligibility uses future completeness. No causal uptime or intervening on-demand forecast.",
    }
    (out / "conditions.txt").write_text(json.dumps(conditions, sort_keys=True, indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8")
    logger.info("WROTE REFRESH REPORT TO %s", out)


# Offline only. Reject incompatible source identities before creating any report.
def main() -> None:
    parser = argparse.ArgumentParser(description="Compare scheduled reads from two stored forecast runs.")
    parser.add_argument("--runs", type=Path, nargs=2, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="a new report directory")
    parser.add_argument("--task-set", choices=("october", "january"), default="october")
    parser.add_argument("--outages", type=Path, help="the outage file of the January runs")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    inputs, record = read_inputs(args.runs, args.snapshot, args.task_set, args.outages)
    write(args.out, table(inputs, record), record)


if __name__ == "__main__":
    main()
