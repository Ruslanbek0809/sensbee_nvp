# Descriptive onboarding map from verified saved runs. No model selection or inference.
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.inference import ewc
from benchmark.metrics import METRICS, relative_skill
from benchmark.report import (
    BLOCK_DAYS, BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, PROBABILISTIC, block_bootstrap, open_slots, sensor_groups,
)
from benchmark.snapshot import git_state, sha256_file
from benchmark.tasks import HORIZON, REPORT_STEPS, SensorTask

logger = logging.getLogger(__name__)

DAYS = (1, 2, 3, 4, 5, 7, 10, 14, 28)
PLAIN = ("chronos2", "chronos_bolt_base", "timesfm25", "tirex", "moirai2_small")
RECIPES = {
    "weather": (*PLAIN, "chronos2+sun", "chronos2+stations"),
    "halls": (*PLAIN, "chronos2+cal", "chronos2+cal_open", "mask0_chronos2_t0.3+cal_open"),
}
DAILY = "ag_snaive96"
LAST = "ag_naive"
REFERENCES = ((DAILY, 28), (LAST, 28))
HALL_LINES = (("ag_snaive672", 14), ("ag_savg672", 28), ("mask0_chronos2_recent_t0.3", 28))
KEY = ["sensor", "model", "context"]


# Return the earliest strictly winning suffix. An unavailable point blocks a claim about the full grid.
def crossover(scores: dict[int, float]) -> str:
    if any(not np.isfinite(scores.get(day, np.nan)) for day in DAYS):
        return "unavailable"
    result = "never"
    for day in reversed(DAYS):
        if scores[day] <= 0:
            break
        result = str(day)
    return result


# A paired comparison needs both complete series and a positive reference mean.
def _ratio(loss: float, reference: float) -> float:
    return loss / reference if reference > 0 else np.nan


# Choose once per sensor and prefix, never per origin. A failed comparator cannot lose by default.
def _better(daily: pd.Series, last: pd.Series) -> str:
    if daily.empty or last.empty or daily.isna().any() or last.isna().any():
        return ""
    return LAST if last.mean() < daily.mean() else DAILY


# Retain the grid even where a comparison is unavailable. Avoid pandas' implicit skip-NaN averages.
def _score(rows: pd.DataFrame, daily: pd.DataFrame, last: pd.DataFrame, point_only: bool,
           opened: pd.DataFrame | None, forecasts: pd.DataFrame, h: int) -> dict:
    own = rows[rows.horizon_steps == h].set_index("origin").sort_index()
    ref = daily[daily.horizon_steps == h].set_index("origin").sort_index()
    naive = last[last.horizon_steps == h].set_index("origin").sort_index()
    better = _better(ref.MASE, naive.MASE)
    comparator = naive.MASE if better == LAST else ref.MASE
    scores = own[list(METRICS)].mean(skipna=False).to_dict()
    # Raw signs use the full paired prefix, independent of the open-slot coverage mask.
    prefix = forecasts[forecasts.step <= h]
    for column in ("q0.1", "q0.5"):
        scores[f"negative_{column}"] = (prefix[column] < 0).mean() if len(prefix) else np.nan
    if point_only:
        scores.update(dict.fromkeys(PROBABILISTIC, np.nan))
    scores["n_coverage_steps"] = 0 if point_only else len(own) * h
    if opened is not None:
        slots = opened[opened.step <= h]
        scores["n_open_steps"] = len(slots)
        scores["n_coverage_steps"] = 0
        scores["COV80"] = np.nan
        if not point_only and len(slots) and len(forecasts):
            scores["n_coverage_steps"] = len(slots)
            band = slots.merge(forecasts, on=["origin", "step"], validate="one_to_one")
            if len(band) != len(slots):
                raise ValueError("INCOMPLETE HALL COVERAGE")
            scores["COV80"] = ((band["q0.1"] <= band.y) & (band.y <= band["q0.9"])).mean()
    mean = low = high = np.nan
    interval_note = "incomplete paired MASE"
    if better and np.isfinite(scores["MASE"]):
        try:
            mean, low, high = block_bootstrap(own.MASE - comparator)
            interval_note = ""
        except ValueError as exc:
            if "DREW ONLY DAYS WITHOUT ORIGINS" not in str(exc):
                raise
            interval_note = str(exc)
            mean = (own.MASE - comparator).mean()
    cosine = ewc(own.MASE, comparator) if better and np.isfinite(scores["MASE"]) else dict(
        low=np.nan, high=np.nan, note="incomplete paired MASE")
    return {
        **scores, "better": better, "simple_tie": bool(better and ref.MASE.mean() == naive.MASE.mean()),
        "daily_MASE": ref.MASE.mean(skipna=False), "last_MASE": naive.MASE.mean(skipna=False),
        "daily_SQL": ref.SQL.mean(skipna=False), "interval_note": interval_note,
        "direction": ("lower" if high < 0 else "higher" if low > 0 else "includes zero") if not interval_note else "",
        "ratio_daily": _ratio(scores["MASE"], ref.MASE.mean(skipna=False)),
        "ratio_SQL_daily": _ratio(scores["SQL"], ref.SQL.mean(skipna=False)),
        "ratio_better": _ratio(scores["MASE"], comparator.mean()) if better else np.nan,
        "delta_MASE": mean, "ci_low": low, "ci_high": high,
        "excludes_zero": bool(low > 0 or high < 0) if np.isfinite(low) else None,
        "ci_low_ewc": cosine["low"], "ci_high_ewc": cosine["high"], "interval_note_ewc": cosine["note"],
        "direction_ewc": ("lower" if cosine["high"] < 0 else "higher" if cosine["low"] > 0 else "includes zero")
        if not cosine["note"] else "",
    }


# Pair all required histories before looking at outcomes. Optional hall lines never change eligibility.
def _pair(sensor: str, group: str, metrics: pd.DataFrame, records: dict) -> tuple[dict, list, dict]:
    required = [(model, day) for model in RECIPES[group] for day in DAYS] + list(REFERENCES)
    supplied = {(model, context): frame for (model, context), frame in metrics.groupby(["model", "context"])}
    frames = {}
    audit = {}
    for model, day in required + (list(HALL_LINES) if group == "halls" else []):
        frame = supplied.get((model, f"{day}d"), metrics.iloc[:0])
        empty = records.get(model, {}).get("empty_cells", {}).get((sensor, f"{day}d"))
        if frame.empty and not empty and (model, day) in required:
            raise ValueError(f"MISSING REQUIRED CELL {sensor} {model} {day}d")
        name = f"{model}@{day}d"
        audit[name] = {"sources": [empty] if empty else sorted(frame.run_id.unique())}
        frames[model, day] = frame
    sets = {key: set(frame.origin) for key, frame in frames.items()}
    paired = sorted(set.intersection(*(sets[key] for key in required)))
    for key, frame in frames.items():
        name = f"{key[0]}@{key[1]}d"
        audit[name].update({
            "excluded": [o.isoformat() for o in sorted(sets[key].difference(paired))],
            "missing": [o.isoformat() for o in sorted(set(paired).difference(sets[key]))],
            "undefined_scale": [o.isoformat() for o in sorted(set(frame.loc[frame.scale.isna(), "origin"]))],
            "failed": [o.isoformat() for o in sorted(set(frame.loc[frame.status == "failed", "origin"]))],
            "fallback": [o.isoformat() for o in sorted(set(frame.loc[frame.status == "fallback", "origin"]))],
        })
    return frames, paired, {"paired": [o.isoformat() for o in paired], "cells": audit}


# Preserve failed origins in the paired population. Suppress scores for an incomplete cell.
def _paired_rows(frame: pd.DataFrame, paired: list) -> pd.DataFrame:
    rows = frame[frame.origin.isin(paired)]
    if len(rows) != len(paired) * len(REPORT_STEPS) or (rows.status == "failed").any():
        return rows.iloc[:0]
    return rows


# All lead curves use the same paired origins as the prefix results. Missing sensors stay in the denominator.
def _leads(predictions: pd.DataFrame) -> np.ndarray:
    if predictions.empty:
        return np.full(HORIZON, np.nan)
    errors = (predictions.y - predictions["q0.5"]).abs()
    return errors.groupby(predictions.step).mean().to_numpy()


# Return one row per sensor, recipe, length and prefix, plus a sensor's 96-step curves and pairing trace.
def _sensor_rows(snapshot: Path, tasks: dict[str, SensorTask], group: str, sensor: str, records: dict,
                 metrics: pd.DataFrame, forecasts: pd.DataFrame, indices: dict) -> tuple:
    frames, paired, audit = _pair(sensor, group, metrics, records)
    opened = None
    if group == "halls":
        slots = open_slots(snapshot, tasks, pd.DataFrame({"sensor": sensor, "origin": paired}))
        opened = slots.loc[slots["open"] == True, ["origin", "step"]]  # noqa: E712
    daily, last = [_paired_rows(frames[key], paired) for key in REFERENCES]
    rows, curves = [], {}
    for (model, days), frame in frames.items():
        context = f"{days}d"
        selected = frame[frame.origin.isin(paired)]
        failed = selected.loc[selected.status == "failed", "origin"].nunique()
        source = audit["cells"][f"{model}@{context}"]
        note = ""
        if not paired:
            note = "no common origins"
        elif source["missing"]:
            note = "incomplete reference"
        elif failed:
            note = "failed on paired origins"
        point = records.get(model, {}).get("model_params", {}).get("point_only", model == "ag_savg672")
        base = {
            "group": group, "sensor": sensor, "model": model, "days": days, "context": context,
            "nominal_steps": days * HORIZON,
            "effective_steps": min(days * HORIZON, 2048) if model in ("chronos_bolt_base", "tirex") else days * HORIZON,
            "historical_profile": model.endswith("+cal_open"),
            "n_undefined_scale": selected.loc[selected.scale.isna(), "origin"].nunique(),
            "n_failed_original": len(source["failed"]), "n_fallback_original": len(source["fallback"]),
            "run_id": "|".join(source["sources"]), "point_only": point, "note": note,
            "n_origins": len(paired), "n_available": frame.origin.nunique(), "n_excluded": len(source["excluded"]),
            "n_missing": len(source["missing"]), "n_failed": failed,
            "n_fallback": selected.loc[selected.status == "fallback", "origin"].nunique(),
        }
        curve = model in ("chronos2", DAILY, LAST)
        predictions = forecasts.iloc[:0]
        if not note:
            predictions = forecasts.iloc[indices[sensor, model, context]]
            predictions = predictions[predictions.origin.isin(paired)].sort_values(["origin", "step"])
        if curve:
            curves[model, days] = _leads(predictions)
        complete = _paired_rows(frame, paired)
        for h in REPORT_STEPS:
            scores = _score(complete, daily, last, point, opened, predictions, h)
            rows.append({**base, "horizon_steps": h, **scores})
    return rows, curves, audit


# Skill is shared by all sensor rows of a type. Apply clipping before the geometric mean.
def _skills(cells: pd.DataFrame) -> None:
    for suffix in ("daily", "better", "SQL_daily"):
        ratios = cells[f"ratio_{suffix}"]
        groups = [cells[name] for name in ("group", "model", "days", "horizon_steps")]
        cells[f"skill_{suffix}"] = ratios.groupby(groups).transform(_skill)


# Never let groupby skip a station without a reference ratio.
def _skill(ratios: pd.Series) -> float:
    if ratios.isna().any():
        return np.nan
    relative = pd.DataFrame({"model": "cell", "relative_error": ratios})
    return float(relative_skill(relative).skill.iloc[0])


# Keep a single denominator per sensor type and list its constituents directly in each aggregate table.
def tables(snapshot: Path, tasks: dict[str, SensorTask], records: dict, metrics: pd.DataFrame,
           forecasts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    rows, crosses, leads, audit = [], [], [], {}
    indices = forecasts.groupby(KEY, sort=False).indices
    groups = sensor_groups(tasks)
    for group, recipes in RECIPES.items():
        sensors = groups.get(group, [])
        if not sensors:
            continue
        curves = []
        for sensor in sensors:
            results, series, audit[sensor] = _sensor_rows(
                snapshot, tasks, group, sensor, records, metrics[metrics.sensor == sensor], forecasts, indices)
            rows.extend(results)
            curves.append(series)
        counts = {s: len(audit[s]["paired"]) for s in sensors}
        base = {"group": group, "n_sensors": len(sensors), "n_origins": sum(counts.values()),
                "origins_by_sensor": json.dumps(counts, sort_keys=True)}
        for model, days in curves[0]:
            values = np.mean([curve[model, days] for curve in curves], axis=0)
            for step, value in enumerate(values, 1):
                leads.append({**base, "model": model, "days": days, "step": step, "minutes": 15 * step,
                              "unit": "°C" if group == "weather" else "visitors", "MAE": value})
        for model in recipes:
            for h in REPORT_STEPS:
                crosses.append({**base, "model": model, "horizon_steps": h})
    cells = pd.DataFrame(rows)
    _skills(cells)
    scores = cells.groupby(["group", "model", "horizon_steps", "days"]).skill_better.first()
    for row in crosses:
        key = (row["group"], row["model"], row["horizon_steps"])
        grid = scores.loc[key].to_dict()
        row["d_star"] = crossover(grid)
        row["complete"] = row["d_star"] != "unavailable"
        row.update({f"skill_{d}d": grid[d] for d in DAYS})
    return cells, pd.DataFrame(crosses), pd.DataFrame(leads), audit



# Keep losses, failed comparisons and negative findings visible next to the descriptive results.
def _summary(population: str, notes: dict, cells: pd.DataFrame, crosses: pd.DataFrame) -> str:
    lines = [f"# Onboarding map · {population}", ""]
    if population.startswith("external"):
        lines += ["Based on data from Deutscher Wetterdienst, averaged over individual values (CC BY 4.0).", ""]
    lines += [
        "Descriptive restricted-history replay on established sensors. October results are exploratory."
        if not population.endswith("january") else
        "Descriptive restricted-history replay on established sensors, on the January period.",
        "History can carry earlier values through forward filling. Bolt and TiRex use at most 2,048 steps.",
        "The stations recipe includes solar inputs and past neighbours. Calendar and solar inputs are known ahead.",
        "The cal_open recipes use a historical profile. The long-run mask uses the fixed 0.3 threshold.",
        "The separate recent mask uses a rolling 28-day profile. Neither mask was retuned.",
        "Hall coverage uses open slots from a common rolling 28-day profile at threshold 0.3.",
        "Negative shares count raw q0.1 and median values below zero across all paired steps in each prefix.",
        "For point-only references both columns describe the same point forecast.",
        "An empty denominator gives no coverage. Point-only references have no probabilistic scores.", "",
        "Both simple references use 28 days. Only their point predictions transfer to shorter histories.",
        "The hindsight hurdle chooses lower mean MASE per sensor and prefix, favouring the comparator.",
        "Exact ties use yesterday. SQL skill always uses yesterday at 28 days.",
        "Skill is one minus the geometric mean of sensor ratios clipped to [0.01, 100].",
        "Positive skill means lower error. Crossover requires strictly positive skill through day 28.",
        "Intervals use paired MASE differences against the fixed hurdle. The primary ones (_ewc) come from the "
        "equal-weighted cosine estimator, the others from circular seven-day Berlin blocks.",
        "These are individual 95% intervals. They support no ranking or simultaneous inference.",
        "Blank estimates indicate unavailable evidence. Failed forecasts stay in the paired population.",
        "The lead curve gives individual-step MAE, averaged equally across sensors. Map windows are prefixes.", "",
        "## Paired origins", "",
        "| Sensor | Paired | Maximum lost in one cell | Paired failures across cells | Paired fallbacks across cells |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, part in cells[cells.horizon_steps == REPORT_STEPS[0]].groupby("sensor"):
        lines.append(f"| {name} | {part.n_origins.iloc[0]} | {part.n_excluded.max()} | "
                     f"{part.n_failed.sum()} | {part.n_fallback.sum()} |")
    for name, note in sorted(notes.items()):
        if note["status"] not in ("ok", "excluded"):
            lines.append(f"\n{name} unavailable ({note['status']}).")
    lines += ["", "## Crossover against the better simple forecast", "",
              "| Type | Recipe | Prefix (h) | Sensors | Origins | First sustained day | Skill at day 28 |",
              "|---|---|---:|---:|---:|---|---:|"]
    for row in crosses.itertuples():
        skill = f"{row.skill_28d:.4f}" if np.isfinite(row.skill_28d) else "unavailable"
        lines.append(f"| {row.group} | {row.model} | {row.horizon_steps // 4} | {row.n_sensors} | "
                     f"{row.n_origins} | {row.d_star} | {skill} |")
    return "\n".join(lines) + "\n"


# Use a fresh directory, keeping the execution timestamp outside the deterministic evidence.
def write_report(out: Path, population: str, notes: dict, inputs: dict, cells: pd.DataFrame,
                 crosses: pd.DataFrame, leads: pd.DataFrame, audit: dict) -> Path:
    folder = out / datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%S%fZ_onboarding")
    folder.mkdir(parents=True, exist_ok=False)
    for name, table in (("map", cells), ("crossover", crosses), ("lead_curve", leads)):
        table.assign(task_set=population).to_csv(folder / f"{name}.csv", index=False)
    (folder / "summary.md").write_text(_summary(population, notes, cells, crosses), encoding="utf-8")
    payload = {
        "version": 1, "code": git_state(), "task_set": population, "task_notes": notes, "period": "test",
        "inputs": inputs, "pairing": audit, "days": DAYS, "horizon_steps": REPORT_STEPS,
        "references": REFERENCES, "tie": DAILY, "scale_days": 28, "open_threshold": 0.3,
        "bootstrap": {"block_days": BLOCK_DAYS, "samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED,
                      "unit": "Berlin day", "method": "circular", "level": 0.95},
        "outputs": {f.name: sha256_file(f) for f in folder.iterdir()},
    }
    (folder / "report.json").write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")
    logger.info("WROTE ONBOARDING REPORT TO %s", folder)
    return folder
