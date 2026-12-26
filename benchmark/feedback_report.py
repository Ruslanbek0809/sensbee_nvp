# Scores the replayed bands (benchmark/feedback_replay.py): the choice of settings on validation, the comparison of
# the variants, the components of claims 6 and 6b, and the factor that each history length needs.
#
# What counts:
# - A forecast is scored when it was issued and all 96 outcomes were observed inside the period. All arms share the
#   same forecasts, so they are compared on the same steps.
# - Coverage pools the open steps (benchmark/report.py: 28-day opening profile >= 0.3) of a sensor, then weights the
#   sensors equally. An open step that a [0, 0] band misses is a miss. SQL uses all 96 steps.
# - Coverage is kept as exact fractions of counts. So "at most 0.01 above the best" and "at least as close to 0.80"
#   don't depend on rounding.
#
# Settings are chosen on validation only. The claims are descriptive: they compare unrounded numbers and test nothing.

import json
import math
from fractions import Fraction
from typing import Optional

import numpy as np
import pandas as pd

from benchmark import feedback_replay as fr, tasks
from benchmark.bands import fit_factor
from benchmark.covariates import berlin
from benchmark.feedback import HIGHEST, LOWEST, widen_steps
from benchmark.metrics import window_metrics
from benchmark.seasons import interval
from benchmark.tasks import HORIZON, QUANTILE_LEVELS, STEP, SensorTask

GAMMAS = (0.02, 0.05, 0.10, 0.20)
WINDOW_DAYS = (7, 14, 28)
GRID = {"online": GAMMAS, "online-3": GAMMAS, "window": WINDOW_DAYS}
FAMILY = ("online", "online-3")  # in the order of preference among ties
CANDIDATES = tuple(fr.arm(variant, setting) for variant, settings in GRID.items() for setting in settings)
TARGET = Fraction(4, 5)
TIE = Fraction(1, 100)
RUN_IN_DAYS = 14
WEEK_ORIGINS = 12
MIN_WEEKS = 4
BOUND_SHARE = 0.10             # a factor at a bound more often than this is flagged
CLAIM6_MARGIN = Fraction(3, 100)
SQL_FACTOR = 1.01
HISTORY_DAYS = (1, 7, 28)
# Recipes of the history table → the recipe whose picked gamma they use.
HISTORY_RECIPES = {"chronos2": "chronos2", "chronos2+sun": "chronos2", fr.STATIONS: fr.STATIONS}


# The Berlin ISO week of each naive-UTC time, e.g. "2026-W14".
def weeks(times: pd.Series | pd.DatetimeIndex) -> list[str]:
    calendar = berlin(pd.DatetimeIndex(times)).isocalendar()
    return [f"{year}-W{week:02d}" for year, week in zip(calendar["year"], calendar["week"])]


# One row per issued forecast and arm: counts of open and covered steps, SQL, and why it isn't scored ("censored": the
# horizon leaves the period; "incomplete": an outcome is missing). A failed or blocked issue has one row, without arm.
# truth: the outcomes before the period's end, without the task's exclusions (Feed.truth).
def score(log: fr.Log, truth: pd.Series, task: SensorTask, end: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for issue in log.issues:
        time = issue["issue"]
        if issue["outcome"] in ("failed", "blocked"):
            rows.append({"issue": time, "arm": "", "status": issue["outcome"]})
        if issue["outcome"] != "issued":
            continue
        y = tasks.target_window(truth, time).to_numpy(dtype=float)
        status = "scored"
        if time + HORIZON * STEP > end:
            status = "censored"
        elif not np.isfinite(y).all():
            status = "incomplete"
        scale = fr.issue_scale(truth, time, task)
        mask, raw = log.open_steps[time], log.raw[time]
        for name, factors in log.served[time].items():
            row = {"issue": time, "arm": name, "status": status, "open": int(mask.sum()), "scale": scale}
            if status == "scored":
                wide = widen_steps(raw, QUANTILE_LEVELS, factors)
                inside = (wide[:, fr.LOW] <= y) & (y <= wide[:, fr.HIGH])
                scores = window_metrics(y, wide, QUANTILE_LEVELS, scale, (HORIZON,))[0]
                row.update(covered=int((inside & mask).sum()), QL=scores["QL"], SQL=scores["SQL"],
                           negative=int((wide < 0).sum()), quantiles=wide.size)
            rows.append(row)
    columns = ["issue", "arm", "status", "open", "covered", "scale", "QL", "SQL", "negative", "quantiles"]
    out = pd.DataFrame(rows).reindex(columns=columns)
    out["week"] = weeks(out["issue"]) if len(out) else []
    return out


# Covered and open steps as an exact share, or None without open steps.
def _share(rows: pd.DataFrame) -> Optional[Fraction]:
    total = int(rows["open"].sum())
    return Fraction(int(rows["covered"].sum()), total) if total else None


# --- Selection on validation --------------------------------------------------------------------------------------

# The preferred setting among tied ones: gamma 0.05 or 28 days, else the smallest gamma or the longest window.
def _prefer(variant: str, settings: list[float]) -> float:
    if variant == "window":
        return 28 if 28 in settings else max(settings)
    return 0.05 if 0.05 in settings else min(settings)


# The mean over the sensors of |coverage - 0.80| for every candidate, or the reason why there is no choice.
# The support is the forecasts issued in the second 14 days whose 24 hours were observed inside the period. It must be
# there for every sensor and candidate; a failed or blocked forecast in those days is a missing part of it.
def objectives(scores: pd.DataFrame, sensors: tuple[str, ...],
               start: dict[str, pd.Timestamp]) -> tuple[dict[str, dict], str]:
    out: dict[str, dict] = {name: {"errors": {}, "steps": {}, "origins": {}} for name in CANDIDATES}
    if not sensors:
        return out, "no sensors for this recipe"
    for sensor in sensors:
        own = scores[(scores["sensor"] == sensor)
                     & (scores["issue"] >= start[sensor] + pd.Timedelta(days=RUN_IN_DAYS))]
        if own["status"].isin(["failed", "blocked"]).any():
            return out, f"failed or blocked forecasts on {sensor}"
        own = own[own["status"] == "scored"]
        support = None
        for name in CANDIDATES:
            rows = own[own["arm"] == name]
            share = _share(rows)
            if share is None:
                return out, f"no scored steps for {name} on {sensor}"
            if support is not None and set(rows["issue"]) != support:
                return out, f"different forecasts for {name} on {sensor}"
            support = set(rows["issue"])
            out[name]["errors"][sensor] = abs(share - TARGET)
            out[name]["steps"][sensor] = int(rows["open"].sum())
            out[name]["origins"][sensor] = len(rows)
    return out, ""


# The choices of one recipe from the objective of each candidate:
# - per variant, the candidates at most 0.01 above that variant's best, and the preferred one of them;
# - for the claim, the same over all online and online-3 candidates together, online first.
# Returns the picks and one row per candidate.
def choose(objective: dict[str, Fraction]) -> tuple[dict[str, str], list[dict]]:
    picks, tied = {}, {}
    for variant, settings in GRID.items():
        names = [fr.arm(variant, setting) for setting in settings]
        best = min(objective[name] for name in names)
        tied[variant] = [name for name in names if objective[name] - best <= TIE]
        picks[variant] = fr.arm(variant, _prefer(variant, [fr.parse_arm(name)[1] for name in tied[variant]]))
    union = [fr.arm(variant, setting) for variant in FAMILY for setting in GRID[variant]]
    best = min(objective[name] for name in union)
    tied["family"] = [name for name in union if objective[name] - best <= TIE]
    variant = next(v for v in FAMILY if any(fr.parse_arm(name)[0] == v for name in tied["family"]))
    picks["family"] = fr.arm(variant, _prefer(variant, [fr.parse_arm(name)[1] for name in tied["family"]
                                                        if fr.parse_arm(name)[0] == variant]))
    rows = [{"arm": name, "variant": fr.parse_arm(name)[0], "setting": fr.parse_arm(name)[1],
             "objective": float(objective[name]), "tied": name in tied[fr.parse_arm(name)[0]],
             "picked": name == picks[fr.parse_arm(name)[0]], "family_tied": name in tied["family"],
             "family_winner": name == picks["family"]} for name in CANDIDATES]
    return picks, rows


# The selection of every recipe: {recipe: {"picks": ..., "reason": ...}} and the full candidate table. A recipe
# without complete support has no picks.
def select(scores: pd.DataFrame, starts: dict[str, pd.Timestamp]) -> tuple[dict, pd.DataFrame]:
    chosen, rows = {}, []
    for recipe, sensors in fr.populations().items():
        found, reason = objectives(scores[scores["recipe"] == recipe], sensors, starts)
        table = [{"arm": name, "variant": fr.parse_arm(name)[0], "setting": fr.parse_arm(name)[1]}
                 for name in CANDIDATES]
        picks: dict[str, str] = {}
        if not reason:
            picks, table = choose({name: sum(cell["errors"].values()) / len(sensors) for name, cell in found.items()})
        chosen[recipe] = {"picks": picks, "reason": reason}
        rows += [{"recipe": recipe, **row, "reason": reason,
                  "sensor_errors": json.dumps({s: float(e) for s, e in found[row["arm"]]["errors"].items()}),
                  "open_steps": json.dumps(found[row["arm"]]["steps"]),
                  "origins": json.dumps(found[row["arm"]]["origins"])} for row in table]
    return chosen, pd.DataFrame(rows)


# True when everything a recipe's settings and frozen factor were fitted on lies before the first test window among
# its sensors. The halls overlap: Schwimmhalle's validation lies inside Eishalle's test.
def chronological(recipe: str, starts: dict[str, pd.Timestamp]) -> bool:
    sensors = fr.populations()[recipe]
    if not sensors:
        return False
    fitted = max(tasks.period_bounds(tasks.TASKS[s], "validation")[1] for s in sensors)
    return fitted <= min((starts[s] for s in sensors if s in starts), default=fitted)


# --- Comparison ---------------------------------------------------------------------------------------------------

# Weekly coverage per sensor, recipe and arm. A week qualifies with at least 12 forecasts that have open steps.
def weekly(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for keys, part in scores[scores["status"] == "scored"].groupby(["recipe", "sensor", "arm", "week"]):
        origins, share = int((part["open"] > 0).sum()), _share(part)
        reason = "" if origins >= WEEK_ORIGINS else f"fewer than {WEEK_ORIGINS} forecasts with open steps"
        rows.append({**dict(zip(("recipe", "sensor", "arm", "week"), keys)), "origins": origins,
                     "open": int(part["open"].sum()), "covered": int(part["covered"].sum()),
                     "COV80": np.nan if share is None else float(share), "qualifies": not reason, "reason": reason})
    return pd.DataFrame(rows, columns=["recipe", "sensor", "arm", "week", "origins", "open", "covered", "COV80",
                                       "qualifies", "reason"])


# The exact numbers of one sensor and arm: coverage, mean weekly |coverage - 0.80| and its weeks, mean SQL.
# SQL is NaN when a scored forecast has no defined scale.
def summary(scores: pd.DataFrame, week_table: pd.DataFrame, recipe: str, sensor: str, name: str) -> dict:
    own = scores[(scores["recipe"] == recipe) & (scores["sensor"] == sensor) & (scores["arm"] == name)
                 & (scores["status"] == "scored")]
    good = week_table[(week_table["recipe"] == recipe) & (week_table["sensor"] == sensor)
                      & (week_table["arm"] == name) & week_table["qualifies"]]
    errors = [abs(Fraction(int(c), int(o)) - TARGET) for c, o in zip(good["covered"], good["open"])]
    return {"coverage": _share(own), "weekly": sum(errors) / len(errors) if errors else None, "weeks": len(errors),
            "SQL": float(own["SQL"].mean(skipna=False)) if len(own) else math.nan, "origins": len(own),
            "open": int(own["open"].sum()), "covered": int(own["covered"].sum()),
            "negative_share": float(own["negative"].sum() / own["quantiles"].sum()) if len(own) else math.nan}


# The factors an arm served, per step group: median, extremes, and how often one sat at a bound.
def _factors(trajectory: pd.DataFrame, issued: set) -> dict:
    out: dict = {"factor_median": {}, "factor_min": {}, "factor_max": {}, "bound_share": {}}
    for group, part in trajectory[trajectory["time"].isin(issued)].groupby("group"):
        out["factor_median"][group] = float(part["factor"].median())
        out["factor_min"][group], out["factor_max"][group] = float(part["factor"].min()), float(part["factor"].max())
        out["bound_share"][group] = float(part["factor"].isin([LOWEST, HIGHEST]).mean())
    return out


# The arms of one recipe under their names in the tables: the five descriptive variants, and the family winner when
# it isn't one of them. A recipe without a selection has only the raw and the fixed band.
def roles(picks: dict[str, str]) -> dict[str, str]:
    if not picks:
        return {"raw": "raw", "fixed": "fixed"}
    named = {"raw": "raw", "fixed": "fixed", **{variant: picks[variant] for variant in GRID}}
    if picks["family"] not in named.values():
        named["family winner"] = picks["family"]
    return named


# One row per recipe, sensor and variant, and per recipe and type with the sensors weighted equally.
# issues, contributions, trajectory: the logs of the replays with recipe and sensor columns.
def comparison(scores: pd.DataFrame, week_table: pd.DataFrame, issues: pd.DataFrame, contributions: pd.DataFrame,
               trajectory: pd.DataFrame, picks: dict[str, dict[str, str]]) -> pd.DataFrame:
    rows = []
    for recipe, sensors in fr.populations().items():
        for role, name in roles(picks[recipe]).items():
            base = {"recipe": recipe, "variant": role, "arm": name, "descriptive": role != "family winner",
                    "family_winner": name == picks[recipe].get("family")}
            by_type: dict[str, list] = {}
            for sensor in sensors:
                own = {t: frame[(frame["recipe"] == recipe) & (frame["sensor"] == sensor)]
                       for t, frame in (("scores", scores), ("issues", issues), ("contributions", contributions),
                                        ("trajectory", trajectory))}
                result = summary(scores, week_table, recipe, sensor, name)
                counts = own["issues"]["outcome"].value_counts()
                states = own["scores"].loc[own["scores"]["arm"] == name, "status"].value_counts()
                feedback = own["contributions"][own["contributions"]["arm"] == name]
                absent = own["contributions"].loc[own["contributions"]["arm"] == "", "reason"].value_counts()
                issued = set(own["issues"].loc[own["issues"]["outcome"] == "issued", "issue"])
                factors = _factors(own["trajectory"][own["trajectory"]["arm"] == name], issued)
                flagged = role not in ("raw", "fixed") and any(v > BOUND_SHARE for v in factors["bound_share"].values())
                kind = tasks.TASKS[sensor].kind
                by_type.setdefault(kind, []).append(result)
                rows.append({**base, "sensor": sensor, "type": kind, "scheduled": len(own["issues"]),
                             **{k: int(counts.get(k, 0)) for k in ("issued", "skipped", "failed", "blocked")},
                             "fallbacks": int((own["issues"]["reason"] == "fallback").sum()),
                             **{k: int(states.get(k, 0)) for k in ("scored", "incomplete", "censored")},
                             "open": result["open"], "covered": result["covered"], **_floats(result),
                             "negative_share": result["negative_share"],
                             **{k: json.dumps(v, sort_keys=True) for k, v in factors.items()}, "at_bound": flagged,
                             "feedback": len(feedback),
                             **{f"feedback_{k}": int(absent.get(k, 0))
                                for k in ("closed", "zero_band", "no_outcome", "pending", "unavailable")}})
            for kind, results in by_type.items():
                rows.append({**base, "sensor": "", "type": kind, "sensors": len(results), **_floats(_mean(results))})
    return pd.DataFrame(rows)


# Sensor results averaged with equal weights. A part that a sensor lacks is missing for the type too.
def _mean(results: list[dict]) -> dict:
    out: dict = {"weeks": min(r["weeks"] for r in results), "SQL": float(np.mean([r["SQL"] for r in results]))}
    for key in ("coverage", "weekly"):
        values = [r[key] for r in results]
        out[key] = None if None in values else sum(values) / len(values)
    return out


# The table columns of a summary() or _mean() result.
def _floats(result: dict) -> dict:
    return {"COV80": math.nan if result["coverage"] is None else float(result["coverage"]),
            "weekly_error": math.nan if result["weekly"] is None else float(result["weekly"]),
            "weeks": result["weeks"], "SQL": result["SQL"]}


# Paired differences to the fixed arm per forecast, for the picked online arm and the family winner:
# - coverage: the mean over forecasts of the difference in their own coverage. Forecasts count equally here, so it
#   need not equal the difference of the pooled coverages. Forecasts without an open step have none and are left out;
# - SQL at 24 hours.
# Intervals: EWC (primary), circular 7-day blocks and single days (seasons.interval), each with a note when it can't
# support a statement. No tests and no correction.
def contrasts(scores: pd.DataFrame, picks: dict[str, dict[str, str]]) -> pd.DataFrame:
    rows = []
    for recipe, sensors in fr.populations().items():
        if not picks[recipe]:
            continue
        named = {"online": picks[recipe]["online"], "family winner": picks[recipe]["family"]}
        for role, name in named.items():
            for sensor in sensors:
                own = scores[(scores["recipe"] == recipe) & (scores["sensor"] == sensor)
                             & (scores["status"] == "scored")]
                for metric in ("coverage", "SQL"):
                    used = own[own["open"] > 0] if metric == "coverage" else own
                    values = used["covered"] / used["open"] if metric == "coverage" else used["SQL"]
                    first, second = (values[used["arm"] == a].set_axis(used.loc[used["arm"] == a, "issue"]).sort_index()
                                     for a in (name, "fixed"))
                    rows.append({"recipe": recipe, "sensor": sensor, "variant": role, "arm": name, "against": "fixed",
                                 "metric": metric, "estimand": "mean of per-forecast differences",
                                 "origins": len(first), **_difference(first, second)})
    return pd.DataFrame(rows)


# The mean paired difference and its three intervals.
def _difference(first: pd.Series, second: pd.Series) -> dict:
    if not len(first) or not np.isfinite([first.to_numpy(float), second.to_numpy(float)]).all():
        note = "no paired forecasts" if not len(first) else "undefined scores"
        return {"difference": math.nan, "note_ewc": note, "note_block7": note, "note_day": note}
    found = interval(first, second)
    return {"difference": found["delta_MASE"],
            **{f"{side}_{name}": found[f"{side}{suffix}"] for name, suffix in
               (("ewc", "_ewc"), ("block7", ""), ("day", "_day")) for side in ("low", "high")},
            **{f"note_{name}": found[f"interval_note{suffix}"] for name, suffix in
               (("ewc", "_ewc"), ("block7", ""), ("day", "_day"))}}


# --- Claims -------------------------------------------------------------------------------------------------------

# The recipe and type pairs of the claims, with the sensors each expects.
def components() -> list[tuple[str, str, tuple[str, ...]]]:
    return [(recipe, kind, tuple(s for s in sensors if tasks.TASKS[s].kind == kind))
            for recipe, sensors in fr.populations().items()
            for kind in {"chronos2": ("regular", "visitors"), fr.STATIONS: ("regular",), fr.MASK: ("visitors",)}[recipe]]


# Claim 6: the fixed band's coverage is within 0.03 of 0.80 per type, judged on the plain recipe. The two other service
# recipes are reported next to it. It uses the fixed arm only, so nothing adaptive can change it.
def claim6(scores: pd.DataFrame, week_table: pd.DataFrame) -> list[dict]:
    rows = []
    for recipe, kind, sensors in components():
        results = {name: [summary(scores, week_table, recipe, s, name) for s in sensors] for name in ("fixed", "raw")}
        cover, raw = (_mean(results[name])["coverage"] if sensors else None for name in ("fixed", "raw"))
        failed = scores[(scores["recipe"] == recipe) & scores["sensor"].isin(sensors)
                        & scores["status"].isin(["failed", "blocked"])]
        limits = []
        if not sensors:
            limits.append("required type absent")
        elif cover is None:
            limits.append("a sensor has no scored open step")
        if len(failed):
            limits.append(f"{len(failed)} failed or blocked issues")
        error = None if cover is None else abs(cover - TARGET)
        rows.append({"claim": "6", "recipe": recipe, "type": kind, "quantity": "coverage error", "arm": "fixed",
                     "judged": recipe == "chronos2", "value": math.nan if error is None else float(error),
                     "threshold": float(CLAIM6_MARGIN), "raw_COV80": math.nan if raw is None else float(raw),
                     "fixed_COV80": math.nan if cover is None else float(cover),
                     "verdict": "incomplete" if limits else "supported" if error <= CLAIM6_MARGIN else "contrary",
                     "limitations": "; ".join(limits),
                     "denominators": json.dumps({s: r["open"] for s, r in zip(sensors, results["fixed"])})})
    return rows


# Both arms must have unique, identical scored origins, masks and qualifying weeks.
def _paired(scores: pd.DataFrame, weeks: pd.DataFrame, recipe: str, sensor: str, winner: str) -> bool:
    def support(frame: pd.DataFrame, key: str) -> bool:
        own = frame[(frame["recipe"] == recipe) & (frame["sensor"] == sensor)]
        a, b = (own[own["arm"] == name].set_index(key)["open"].sort_index() for name in (winner, "fixed"))
        return a.index.is_unique and a.equals(b)

    return support(scores[scores["status"] == "scored"], "issue") and support(weeks[weeks["qualifies"]], "week")


# Claim 6b: the family winner against the fixed arm for each recipe and type, on three inequalities at once: coverage at
# least as close to 0.80, a smaller weekly error, and SQL at most 1 % worse.
# A component lacks evidence when a sensor has fewer than 4 qualifying weeks, failed or blocked forecasts, or an
# undefined SQL. A type without any sensor in the period lacks all of it. The numbers are shown anyway.
# starts: the sensors' period starts. confirmatory: True for the later period only.
# The last row is the overall answer. It is "confirmed" only when every component is supported by complete evidence, the
# settings are older than every window, and the period is the confirmatory one.
def claim6b(scores: pd.DataFrame, week_table: pd.DataFrame, issues: pd.DataFrame, picks: dict[str, dict[str, str]],
            starts: dict[str, pd.Timestamp], confirmatory: bool) -> list[dict]:
    rows = []
    for recipe, kind, sensors in components():
        limits = [] if not sensors or chronological(recipe, starts) else ["settings overlap a test window"]
        base = {"claim": "6b", "recipe": recipe, "type": kind, "judged": True}
        winner = picks.get(recipe, {}).get("family")
        if not sensors or winner is None:
            if not sensors:
                limits.append("required type absent")
            if winner is None:
                limits.append("no locked settings")
            rows.append({**base, "quantity": "all", "verdict": "incomplete", "limitations": "; ".join(limits)})
            continue
        unpaired = [s for s in sensors if not _paired(scores, week_table, recipe, s, winner)]
        if unpaired:
            limits.append(f"unpaired support on {', '.join(unpaired)}")
            rows.append({**base, "quantity": "all", "verdict": "incomplete", "limitations": "; ".join(limits)})
            continue
        results = {name: [summary(scores, week_table, recipe, s, name) for s in sensors] for name in (winner, "fixed")}
        for sensor, result, ref in zip(sensors, results[winner], results["fixed"]):
            own = issues[(issues["recipe"] == recipe) & (issues["sensor"] == sensor)]
            if result["weeks"] < MIN_WEEKS:
                limits.append(f"{sensor}: {result['weeks']} of {MIN_WEEKS} weeks")
            for outcome in ("failed", "blocked"):
                if (own["outcome"] == outcome).any():
                    limits.append(f"{sensor}: {int((own['outcome'] == outcome).sum())} {outcome}")
            if not math.isfinite(result["SQL"]) or not math.isfinite(ref["SQL"]):
                limits.append(f"{sensor}: undefined SQL")
        own, fixed = _mean(results[winner]), _mean(results["fixed"])
        incomplete = any(limit != "settings overlap a test window" for limit in limits)
        checks = []
        for quantity, key in (("coverage error", "coverage"), ("weekly error", "weekly")):
            a, b = own[key], fixed[key]
            if key == "coverage" and None not in (a, b):
                a, b = abs(a - TARGET), abs(b - TARGET)
            holds = None if None in (a, b) else a <= b if key == "coverage" else a < b
            checks.append((quantity, a, b, holds))
        a, b = own["SQL"], SQL_FACTOR * fixed["SQL"]
        checks.append(("SQL", a, b, a <= b if math.isfinite(a) and math.isfinite(b) else None))
        for quantity, a, b, holds in checks:
            verdict = "contrary" if holds is False else "incomplete" if holds is None or incomplete else "supported"
            count = {"coverage error": "open", "weekly error": "weeks", "SQL": "origins"}[quantity]
            rows.append({**base, "quantity": quantity, "arm": winner, "denominator_unit": count,
                         "value": math.nan if a is None else float(a), "threshold": math.nan if b is None else float(b),
                         "verdict": verdict, "limitations": "; ".join(limits),
                         "denominators": json.dumps({s: r[count] for s, r in zip(sensors, results[winner])})})
    overall = confirmatory and all(r["verdict"] == "supported" and not r["limitations"] for r in rows)
    rows.append({"claim": "6b", "recipe": "", "type": "", "quantity": "overall", "judged": True,
                 "verdict": "confirmed" if overall else "not confirmed",
                 "limitations": "" if confirmatory else "exploratory period"})
    return rows


# --- The factor per history length --------------------------------------------------------------------------------

# For 1, 7 and 28 days of history: the factor fitted on that cell's own validation forecasts, and where the online arm
# settles when it starts there (its median over the second half of the test window). Descriptive: it chooses nothing.
# cells: {(recipe, period): {(sensor, days): Cell}}. gammas: {recipe: the picked online gamma}.
def by_history(cells: dict, gammas: dict[str, float], frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for recipe, source in HISTORY_RECIPES.items():
        for sensor in fr.populations()["chronos2" if recipe == "chronos2" else fr.STATIONS]:
            for days in HISTORY_DAYS:
                row = {"recipe": recipe, "sensor": sensor, "days": days, "gamma": gammas.get(source, math.nan),
                       "gamma_from": source, "validation_factor": math.nan, "second_half_median": math.nan}
                fitted, tested = (cells.get((recipe, p), {}).get((sensor, days)) for p in ("validation", "test"))
                ok = [] if fitted is None else [i for i, s in enumerate(fitted.status) if s != "failed"]
                if not ok or tested is None or source not in gammas:
                    rows.append({**row, "available": False, "reason": "no locked gamma" if source not in gammas
                                 else "no stored forecasts"})
                    continue
                factor, covered = fit_factor(fitted.y[ok].ravel(), fitted.raw[ok].reshape(-1, len(QUANTILE_LEVELS)),
                                             QUANTILE_LEVELS)
                name = fr.arm("online", gammas[source])
                task = tasks.TASKS[sensor]
                start, end = tasks.period_bounds(task, "test")
                feed = fr.Feed(frames, sensor, task, "chronos2")
                decide, observe = fr.benchmark(feed, "test", tested.context_days)
                position = fr.start_position({}, recipe, [name], fr.season_of(task.kind, start), start=factor)
                _, log = fr.replay(position, start, end, decide, observe, tested.forecast)
                late = [f[name][0] for time, f in log.served.items() if time >= start + (end - start) / 2]
                rows.append({**row, "validation_factor": factor, "validation_COV80": covered,
                             "second_half_median": float(np.median(late)) if late else math.nan,
                             "second_half_issues": len(late), "validation_run": fitted.run_id,
                             "test_run": tested.run_id, "available": bool(late),
                             "reason": "" if late else "no forecasts in the second half"})
    return pd.DataFrame(rows)
