# Exploratory seasonal summaries. All support comes from the calendar, never forecast success.
import hashlib
import itertools
import json
import logging
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark import inference as ew, report, season_inputs as src, tasks as t
from benchmark.inference import constant_difference
from benchmark.metrics import METRICS
from benchmark.onboarding import DAILY, LAST, PLAIN, crossover
from benchmark.snapshot import git_state, sha256_file

logger = logging.getLogger(__name__)
SUN = "chronos2+sun"
STATIONS = "chronos2+stations"
GRID = ("chronos2", SUN)
SKILLS = ("daily", "SQL_daily", "better")
BERLIN = "Europe/Berlin"


# All window and resampling labels refer to the local issue day.
def local(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index.tz_localize("UTC").tz_convert(BERLIN).tz_localize(None)


# A stable support address, also for empty windows.
def digest(index: pd.DatetimeIndex) -> str:
    return hashlib.sha256(index.asi8.astype("<i8").tobytes()).hexdigest()


# Reindex on the planned pairs. Preserve an absent job separately from a failed forecast.
def prefix(cells: dict, key: tuple, origins: pd.DatetimeIndex, h: int) -> pd.DataFrame:
    if key not in cells:
        return pd.DataFrame(index=origins, columns=[*METRICS, "scale", "eligible_steps", "hits", "negative_low",
                                                    "negative_median", "negative_deciles", "crossings"],
                            dtype=float).assign(status="absent")
    result = cells[key][0].xs(h, level="horizon_steps").loc[origins]
    if not result.index.equals(origins):
        raise ValueError("UNPAIRED PREFIX")
    return result


# Clip individual ratios only during aggregation.
def skill(values: list) -> float:
    return 1-float(np.exp(np.log(np.clip(values, .01, 100)).mean())) if len(values) else np.nan


# Each loss series must be complete. Partial observations are retained separately.
def score(a: pd.DataFrame, b: pd.DataFrame, h: int, last: pd.DataFrame | None = None) -> dict:
    n = len(a)
    if not a.index.equals(b.index) or (last is not None and not a.index.equals(last.index)):
        raise ValueError("UNPAIRED SCORE")
    ok = a.status.isin(["ok", "fallback"]) & b.status.isin(["ok", "fallback"])
    complete = bool(n and ok.all())
    point = "point_only" in a and a.point_only.any()
    row = dict(paired=n, qualifying=n >= 30, complete=complete, usable=int(ok.sum()),
               unscaled=int((ok & a.MASE.isna()).sum()), undefined=int((a.scale.isna() & ok).sum()),
               distinct_days=local(a.index).normalize().nunique(), pair_sha256=digest(a.index))
    for label, frame in (("", a), ("daily_", b)):
        for status in ("failed", "fallback", "absent"):
            row[label+status] = int(frame.status.eq(status).sum())
    for col in METRICS[:-1]:
        row["partial_"+col] = a.loc[ok, col].mean() if n >= 30 and not complete else np.nan
        row[col] = a[col].mean(skipna=False) if complete and n >= 30 else np.nan
        row["median_"+col] = a[col].median(skipna=False) if complete and n >= 30 else np.nan
    hits, steps = (int(a.loc[ok, col].sum()) for col in ("hits", "eligible_steps"))
    row.update(hits=hits, eligible_steps=steps, crossings=a.loc[ok, "crossings"].sum(),
               COV80=hits/steps if complete and steps and n >= 30 else np.nan)
    for col in ("negative_low", "negative_median", "negative_deciles"):
        divisor = n*h*(9 if col == "negative_deciles" else 1)
        row[col] = a[col].sum()/divisor if complete and not point and n >= 30 else np.nan
    refs = {"daily": b.MASE, "SQL_daily": b.SQL}
    if last is not None:
        yesterday, naive = b.MASE.mean(skipna=False), last.MASE.mean(skipna=False)
        better = "" if not np.isfinite([yesterday, naive]).all() else LAST if naive < yesterday else DAILY
        row.update(better=better, simple_tie=bool(better and yesterday == naive), last_MASE=naive)
        refs["better"] = (last if better == LAST else b).MASE if better else b.MASE*np.nan
        row.update(interval(a.MASE, refs["better"]) if complete and n >= 30 else {"interval_note": "incomplete"})
    for name, reference in refs.items():
        metric = "SQL" if name == "SQL_daily" else "MASE"
        mean = reference.mean(skipna=False)
        ratio = row[metric]/mean if mean > 0 else np.nan
        row[name+"_reference"] = mean if n >= 30 else np.nan
        row["ratio_"+name] = ratio
        row["skill_"+name] = skill([ratio])
    return row


# Explicit origin lists distinguish calendar losses from predicted failures and missing jobs.
def support(own: pd.DatetimeIndex, ref: pd.DatetimeIndex, a: pd.DataFrame, b: pd.DataFrame) -> dict:
    pairs = a.index
    result = dict(original=len(own), daily_original=len(ref), lost=len(own.difference(pairs)),
                  daily_lost=len(ref.difference(pairs)))
    groups = dict(lost=own.difference(pairs), daily_lost=ref.difference(pairs),
                  undefined=pairs[a.scale.isna() & a.status.isin(["ok", "fallback"])],
                  unscaled=pairs[a.MASE.isna() & a.status.isin(["ok", "fallback"])])
    for name, frame in (("", a), ("daily_", b)):
        for status in ("failed", "fallback", "absent"):
            groups[name+status] = pairs[frame.status == status]
    return {**result, **{k+"_utc": "|".join(v.strftime("%Y-%m-%dT%H")) for k, v in groups.items()}}


# Never silently remove a failed qualifying sensor. Day overlap is reported separately from sensor counts.
def aggregate(rows: pd.DataFrame) -> dict:
    group = rows[rows.qualifying]
    dates = list(group.dates)
    result = dict(roster="|".join(sorted(group.sensor)), sensors=len(group), paired=int(group.paired.sum()),
                  distinct_days=len(set.union(*dates)) if dates else 0,
                  shared_days=len(set.intersection(*dates)) if dates else 0,
                  eligible_steps=group.eligible_steps.sum(), hits=group.hits.sum())
    for name in SKILLS:
        if "ratio_"+name in rows:
            result["skill_"+name] = skill(group["ratio_"+name].tolist())
    for k in (*METRICS, "negative_low", "negative_median", "negative_deciles"):
        result[k] = group[k].mean(skipna=False)
    return result


# Derive both single-sensor and equal-sensor tables without pooling networks.
def summaries(plan: dict, cells: dict, calendars: dict, groups: dict, seasonal: bool) -> tuple:
    rows, curves = [], []
    for s, group in sorted(groups.items()):
        table = calendars[s, False]
        idx = pd.DatetimeIndex(table.origin)
        dates = local(idx)
        labels = dates.strftime("%Y-%m")
        if seasonal:
            labels = np.select([dates.month.isin([11, 12, 1]), dates.month.isin([2, 3, 4])],
                               ["NDJ", "FMA"], default="MJJ") if group != "halls" else np.repeat("hall", len(idx))
        for window in pd.unique(labels):
            candidates = idx[labels == window]
            daily = s, DAILY, 28
            last = s, LAST, 28
            ref = candidates.intersection(plan[daily])
            common = ref.intersection(plan[last])
            for model in GRID[:1] if group == "halls" else GRID:
                for d in t.SEASON_GRID:
                    common = common.intersection(plan[s, model, d])
            for key, origins in sorted(plan.items()):
                sensor, model, d = key
                if sensor != s:
                    continue
                own = candidates.intersection(origins)
                pairs = own.intersection(common if seasonal else ref)
                info = dict(group=group, sensor=s, window=window, model=model, days=d)
                for h in t.REPORT_STEPS:
                    a, b = prefix(cells, key, pairs, h), prefix(cells, daily, pairs, h)
                    if model == "ag_savg672":
                        a = a.assign(point_only=True)
                    naive = prefix(cells, last, pairs, h) if seasonal else None
                    rows.append(dict(**info, horizon=h, dates=set(local(pairs).date), **support(own, ref, a, b),
                                     **score(a, b, h, naive)))
                if seasonal and model in ("chronos2", LAST, DAILY):
                    curve = np.full(96, np.nan)
                    if key in cells and len(pairs) >= 30:
                        curve = cells[key][1][origins.get_indexer(pairs)].mean(axis=0)
                    curves.append({**info, "paired": len(pairs), **dict(zip(range(1, 97), curve))})
    frame = pd.DataFrame(rows)
    keys = ["group", "window", "model", "days", "horizon"]
    types = [{**dict(zip(keys, k)), **aggregate(g)} for k, g in frame.groupby(keys)]
    return frame, pd.DataFrame(types), pd.DataFrame(curves)


# Keep the observed effect and both diagnostic limits even if a decision is unavailable.
def interval(values: pd.Series, reference: pd.Series | None = None) -> dict:
    delta = values if reference is None else values-reference
    if delta.empty or not np.isfinite(delta).all():
        return dict(interval_note="missing paired MASE", delta_MASE=np.nan)
    fixed = (delta.nunique() == 1 if reference is None else
             constant_difference(values.to_numpy(float), reference.to_numpy(float)))
    dates = local(delta.index).normalize()
    span = (dates.max()-dates.min()).days+1
    # A draw sums up to four observations per day, then span day totals, then divides.
    # Allow for rounding at both endpoints (two half-epsilons per operation).
    resolution = np.finfo(float).eps * (span + 4) * delta.abs().max()
    mean = float(delta.mean())
    result = dict(delta_MASE=mean, small=abs(mean) <= .02, span=span)
    for size, suffix in ((7, ""), (1, "_day")):
        try:
            _, lo, hi = report.block_bootstrap(delta.sort_index(), block_days=size)
            note = ("short span" if span < 14 else "degenerate limits" if
                    not np.isfinite([lo, hi]).all() or fixed or hi-lo <= resolution else "")
        except ValueError as exc:
            if "DREW ONLY DAYS WITHOUT ORIGINS" not in str(exc):
                raise
            lo = hi = np.nan
            note = "empty draw"
        result.update({"low"+suffix: lo, "high"+suffix: hi, "interval_note"+suffix: note,
                       "direction"+suffix: "" if note else "lower" if hi < 0 else "higher" if lo > 0 else "includes zero",
                       "excludes_zero"+suffix: None if note else bool(hi < 0 or lo > 0)})
    effect = ew.ewc(values, values*0. if reference is None else reference)
    lo, hi, note = effect["low"], effect["high"], effect["note"]
    result.update(low_ewc=lo, high_ewc=hi, interval_note_ewc=note,
                  direction_ewc="" if note else "lower" if hi < 0 else "higher" if lo > 0 else "includes zero",
                  excludes_zero_ewc=None if note else bool(hi < 0 or lo > 0))
    return result


# Recompute the same estimands on the shared roster of every pair of weather seasons.
def matched(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["group", "model", "days", "horizon"]
    for k, g in frame[frame.group != "halls"].groupby(keys):
        for left, right in itertools.combinations(("NDJ", "FMA", "MJJ"), 2):
            a, b = [g[(g.window == w) & g.qualifying] for w in (left, right)]
            roster = set(a.sensor) & set(b.sensor)
            x, y = [aggregate(part[part.sensor.isin(roster)]) for part in (a, b)]
            row = dict(zip(keys, k))
            row.update(left=left, right=right, roster=x["roster"])
            for name in sorted(x.keys()-{"roster"}):
                row["left_"+name], row["right_"+name] = x[name], y[name]
                row["difference_"+name] = x[name]-y[name]
            rows.append(row)
    return pd.DataFrame(rows).reindex(sorted(rows[0]), axis=1) if rows else pd.DataFrame()


# Only full recipes have a crossover. Include each sensor and its network/type separately.
def crossings(frame: pd.DataFrame, types: pd.DataFrame) -> pd.DataFrame:
    keys = ["group", "sensor", "window", "model", "horizon"]
    rows = []
    for data in (frame, types.assign(sensor="type")):
        for key, g in data[data.model.isin(GRID)].groupby(keys):
            rows.append({**dict(zip(keys, key)), "crossover": crossover(dict(zip(g.days, g.skill_better)))})
    return pd.DataFrame(rows)


# Preserve the lead number and original unit. Require all qualifying sensors at every step.
def lead_types(curves: pd.DataFrame) -> pd.DataFrame:
    keys = ["group", "window", "model", "days"]
    rows = []
    for key, part in curves.groupby(keys):
        g = part[part.paired >= 30]
        means = g[list(range(1, 97))].mean(skipna=False)
        rows.append({**dict(zip(keys, key)), "roster": "|".join(sorted(g.sensor)), **means.to_dict()})
    return pd.DataFrame(rows)


# Ordered independent comparisons. No month, network, or recipe can form a separate correction family.
def family(groups: dict) -> list:
    sensors = sorted(groups)
    plain = [(s, m, DAILY, 28) for s in sensors for m in PLAIN]
    statistical = [(s, "chronos2", "ag_savg672" if groups[s] == "halls" else "sf_mstl_arima", 28)
                   for s in sensors]
    controls = [(s, STATIONS, SUN, d) for s in sensors if groups[s] != "halls" for d in (1, 28)]
    return plain + statistical + controls


# Evaluate the requested lag exactly, including the HAC variance guard before Harvey adjustment.
def dm(a: np.ndarray, b: np.ndarray, lag: int) -> dict:
    from statsmodels.tsa.api import diebold_mariano_test

    n = len(a)
    out = dict(lags=lag, statistic=np.nan, pvalue=np.nan, variance=np.nan)
    if n <= max(4, lag):
        return dict(out, reason="insufficient pairs")
    if len(b) != n or not np.isfinite([a, b]).all():
        return dict(out, reason="missing loss")
    diff = a-b
    if np.allclose(a, b):
        return dict(out, reason="identical losses")
    if constant_difference(a, b):
        return dict(out, reason="constant difference")
    centered = diff-diff.mean()
    variance = (centered@centered + 2*sum((1-j/(lag+1))*(centered[j:]@centered[:-j])
                                          for j in range(1, lag+1)))/n
    out["variance"] = variance
    if not np.isfinite(variance) or variance <= 0:
        return dict(out, reason="invalid variance")
    result = diebold_mariano_test(np.zeros(n), a, b, criterion=lambda y, f: f, horizon=4, harvey_adj=True, lags=lag)
    if result.lags != lag or not np.isfinite(result.statistic) or not 0 <= result.pvalue <= 1:
        return dict(out, reason="invalid DM")
    return dict(out, statistic=result.statistic, pvalue=result.pvalue, reason="")


# Preserve the other bandwidth when one is unavailable. The verdict is the primary EWC decision,
# verdict_bandwidth the former decision over the two lag settings.
def correct(keys: list, observations: list) -> pd.DataFrame:
    if len(set(keys)) != len(keys):
        raise ValueError("DUPLICATE PLANNED FS POSITION")
    lookup = {}
    for key, row in observations:
        if key in lookup or key not in keys:
            raise ValueError("DUPLICATE OR UNEXPECTED FS POSITION")
        lookup[key] = row
    rows = []
    for s, m, b, d in keys:
        row = dict(sensor=s, model=m, against=b, days=d, reason="absent", reason_28="absent",
                   reason_ewc="absent", pvalue=np.nan, pvalue_28=np.nan, pvalue_ewc=np.nan, mean_MAE_difference=np.nan)
        row.update(lookup.get((s, m, b, d), {}))
        rows.append(row)
    data = pd.DataFrame(rows)
    for suffix in ("", "_28", "_ewc"):
        p = data["pvalue"+suffix]
        if not p.dropna().between(0, 1).all():
            raise ValueError("INVALID P VALUE")
        adjusted, sig = report.holm(p)
        data["holm"+suffix] = adjusted
        data["significant"+suffix] = sig.astype("boolean").mask(p.isna())
    verdicts = []
    for r in data.itertuples():
        if pd.isna(r.significant) or pd.isna(r.significant_28):
            verdicts.append("incomplete")
        elif r.significant and r.significant_28:
            verdicts.append("robust favorable" if r.mean_MAE_difference < 0 else "robust contrary")
        else:
            verdicts.append("bandwidth-sensitive" if r.significant or r.significant_28 else "inconclusive")
    primary = [ew.verdict(s is not pd.NA and bool(s), d, s is not pd.NA)
               for s, d in zip(data.significant_ewc, data.mean_MAE_difference)]
    return data.assign(verdict=primary, verdict_bandwidth=verdicts)


# Use chronological whole-window losses. Negative differences favor the first arm.
def inference(keys: list, plan: dict, cells: dict) -> pd.DataFrame:
    observed = []
    for key in keys:
        s, model, base, days = key
        first, second = (s, model, days), (s, base, days)
        x, y = plan[first], plan[second]
        pairs = x.intersection(y).sort_values()
        a, b = prefix(cells, first, pairs, 96), prefix(cells, second, pairs, 96)
        n = len(pairs)
        counts = pd.Series(pairs).diff().dt.total_seconds().div(3600).value_counts().sort_index()
        delta = a.MAE-b.MAE
        row = dict(paired=n, pair_sha256=digest(pairs), spacing_hours=json.dumps(counts.to_dict()),
                   days_observed=local(pairs).normalize().nunique(), mean_MAE_difference=delta.mean(skipna=False),
                   mean_QL_difference=(a.QL-b.QL).mean(skipna=False), **interval(a.MASE, b.MASE))
        for label, frame, idx in (("first", a, x), ("second", b, y)):
            row[label+"_original"] = len(idx)
            valid = frame.status.isin(["ok", "fallback"])
            hits = int(frame.loc[valid, "hits"].sum())
            steps = int(frame.loc[valid, "eligible_steps"].sum())
            row[label+"_hits"] = hits
            row[label+"_eligible_steps"] = steps
            row[label+"_COV80"] = hits/steps if valid.all() and steps else np.nan
            row[label+"_unscaled"] = int((valid & frame.MASE.isna()).sum())
            row[label+"_lost_utc"] = "|".join(idx.difference(pairs).strftime("%Y-%m-%dT%H"))
            for status in ("failed", "fallback", "absent"):
                row[label+"_"+status] = int(frame.status.eq(status).sum())
        if model == STATIONS:
            row["gain"] = -row["delta_MASE"]
        if not row["interval_note"]:
            lo, hi = row["low"], row["high"]
            row["equivalence_block7"] = ("supported" if -.02 <= lo <= hi <= .02 else
                                         "contrary" if lo > .02 or hi < -.02 else "inconclusive")
        if not row.get("interval_note_ewc", "missing"):
            lo, hi = row["low_ewc"], row["high_ewc"]
            row["equivalence"] = ("supported" if ew.equivalent(lo, hi) else
                                  "contrary" if lo > ew.EQUIVALENCE_MARGIN or hi < -ew.EQUIVALENCE_MARGIN else
                                  "inconclusive")
        for suffix, lag in (("", max(3, math.ceil(n**(1/3)))), ("_28", 28)):
            result = dm(a.MAE.to_numpy(float), b.MAE.to_numpy(float), lag)
            row.update({name+suffix: value for name, value in result.items()})
        cosine = ew.ewc(a.MAE.astype(float), b.MAE.astype(float))
        row.update(statistic_ewc=cosine["statistic"], pvalue_ewc=cosine["pvalue"], terms_ewc=cosine["terms"],
                   reason_ewc=cosine["note"])
        observed.append((key, row))
    return correct(keys, observed)


# Seal the inventories and ordered pair addresses before opening any loss file.
def inventory(plan: dict, groups: dict) -> tuple:
    keys = family(groups)
    jobs = []
    for (s, m, d), idx in sorted(plan.items()):
        jobs.append(dict(sensor=s, model=m, days=d, seed=0, eligible=len(idx), sha256=digest(idx)))
    pairs = []
    for s, m, b, d in keys:
        idx = plan[s, m, d].intersection(plan[s, b, d]).sort_values()
        pairs.append(dict(sensor=s, model=m, against=b, days=d, paired=len(idx), sha256=digest(idx)))
    return keys, pd.DataFrame(jobs), pd.DataFrame(pairs)


# Stream addresses and failures without building a second copy of all prefix rows.
def ledger(out: Path, cells: dict) -> None:
    columns = ["sensor", "context", "status", "context_steps", "scale", *METRICS, "run_id", "effective_steps",
               "metric_row", "first_step_row", "hits", "eligible_steps", "open_steps", "negative_low",
               "negative_median", "negative_deciles", "crossings", "model", "seed", "days"]
    with (out/"sources.csv").open("x") as sources, (out/"failures.csv").open("x") as failures:
        for i, ((s, m, d), (frame, _)) in enumerate(sorted(cells.items())):
            rows = frame.assign(model=m, seed=0, days=d)
            clipped = [k for k in rows if k.startswith("clipped_")]
            if clipped:
                file = out/"clipped_visitors.csv"
                rows[["sensor", "model", "days", "status", "run_id", "metric_row", "eligible_steps",
                      *clipped]].to_csv(file, mode="a", header=not file.exists())
            rows = rows[columns]
            rows.to_csv(sources, header=i == 0)
            rows[rows.status != "ok"].to_csv(failures, header=i == 0)


# Verify the libraries executing inference independently of the supplied run records.
def reporting_environment() -> dict:
    import scipy
    import statsmodels

    actual = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                  scipy=scipy.__version__, statsmodels=statsmodels.__version__)
    expected = dict(src.VERSIONS, scipy=src.PACKAGES["scipy"], statsmodels=src.PACKAGES["statsmodels"])
    for name, version in expected.items():
        if actual[name] != version:
            raise ValueError(f"REPORTING ENVIRONMENT MISMATCH {name}: expected {version}, got {actual[name]}")
    return actual


# Joint exploratory report. An incomplete inventory remains visible and cannot become release evidence.
def build(snapshot: Path, peer: Path, runs: list[Path], out: Path) -> Path:
    if out.exists() or out.is_symlink() or not runs:
        raise ValueError("REQUIRE EXPLICIT INPUTS AND FRESH OUTPUT ROOT")
    out = t.check_season_output(out, snapshot, peer, *runs)
    environment = reporting_environment()
    networks, calendars, plan = src.population(snapshot, peer)
    groups = {s: "halls" if task.kind == "visitors" else "DWD" if net == "external" else "SensBee"
              for net, (_, roster, _, _) in networks.items() for s, task in roster.items()}
    keys, jobs, manifest = inventory(plan, groups)
    calendar = pd.concat([frame.assign(sensor=s, grid=g) for (s, g), frame in sorted(calendars.items())])
    seals = {name: src.fingerprint(frame) for name, frame in
             (("population", jobs), ("calendar", calendar), ("FS", manifest))}
    cells, evidence = src.load_runs(runs, networks)
    jobs = jobs.copy()
    jobs["present"] = [(r.sensor, r.model, r.days) in cells for r in jobs.itertuples()]
    monthly, months, _ = summaries(plan, cells, calendars, groups, False)
    seasonal, seasons, leads = summaries(plan, cells, calendars, groups, True)
    tests = inference(keys, plan, cells)
    if tests.pair_sha256.tolist() != manifest.sha256.tolist():
        raise ValueError("FS SUPPORT CHANGED")
    tables = dict(calendar=calendar, support=jobs, monthly=monthly, monthly_types=months,
                  seasonal=seasonal, seasonal_types=seasons, matched=matched(seasonal),
                  crossover=crossings(seasonal, seasons), leads=leads, lead_types=lead_types(leads),
                  fs_manifest=manifest, fs=tests)
    out.mkdir(parents=True, exist_ok=False)
    directory = out / datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%SZ_seasons")
    directory.mkdir()
    ledger(directory, cells)
    for name, frame in tables.items():
        if "dates" in frame:
            frame = frame.assign(dates=frame.dates.map(lambda dates: "|".join(map(str, sorted(dates)))))
        frame.to_csv(directory/f"{name}.csv", index=False)
    missing = int((~jobs.present).sum())
    failed = sum(context["failed"] for run in evidence.values() for counts in run["record"]["counts"].values()
                 for context in counts["contexts"].values())
    summary = f"""# Exploratory seasonal sensitivity

{len(runs)} jobs supplied. {missing} planned sensor and length cells absent. {failed} failed forecasts.
{len(tests)} FS positions. {int(tests.verdict.eq('incomplete').sum())} incomplete directional comparisons.
FS uses one Holm family. The verdict comes from the equal-weighted cosine test, the two DM bandwidths are sensitivity. Negative differences favor the first model. Gain reverses the sign.
Intervals are descriptive. No simultaneous coverage, crossover confidence, indirect ranking or January selection.
Monthly pairs can differ. Use common support for rankings. Dates are Berlin issue dates within UTC windows.
Absent months outside the windows are out of scope. The 30-origin rule applies before losses.
Lead columns 1–96 give mean absolute error in °C or visitors. Blank scores are unavailable.
Coverage uses raw inclusive bands and recent open steps for halls. Negative shares include closed slots.
The halls share an event stream. The 0.3 threshold was selected retrospectively on later validation periods.
Short histories still use earlier eligibility, scale and profile information. Regional weather and partial-year
coverage limit interpretation. Checkpoint publication does not rule out pretraining exposure.
Based on data from Deutscher Wetterdienst, averaged over individual values. CC BY 4.0.
"""
    (directory/"summary.md").write_text(summary)
    root = Path(__file__).resolve().parents[1]
    sources = [*sorted((root/"benchmark").rglob("*.py")),
               *(root/"scripts"/name for name in ("season_report.py", "run_harness.py", "make_report.py"))]
    provenance = dict(code=git_state(), source_hashes={str(p.relative_to(root)): sha256_file(p) for p in sources},
                      reporting_environment=environment, runs=evidence, seals=seals,
                      snapshots=[str(p.resolve()) for p in (snapshot, peer)],
                      command=["scripts/season_report.py", "--snapshot", str(snapshot), "--peer-snapshot", str(peer),
                               "--runs", *sorted(map(str, runs)), "--out", "<fresh-root>"],
                      settings=dict(primary_test="ewc", ewc_scale=ew.EWC_SCALE, seed=0, alpha=.05, bootstrap=2000, blocks=[7, 1], margin=.02,
                                    min_pairs=30, min_days=14, threshold=.3, calendar=BERLIN),
                      files={p.name: sha256_file(p) for p in directory.iterdir()})
    (directory/"provenance.json").write_text(src.canonical(provenance)+"\n")
    return directory
