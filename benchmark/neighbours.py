# Weather controls of one period, October or January. Pair formal contrasts separately from the common descriptive grid.
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark import inference, onboarding, report, tasks
from benchmark.metrics import METRICS
from benchmark.neighbour_inputs import SNAPSHOTS, Cell, load_inputs, paired
from benchmark.runner import SHORT_TARGET_DAYS
from benchmark.snapshot import git_state, sha256_file

logger = logging.getLogger(__name__)
POPULATIONS = {"october": "SensBee", "external": "DWD", "january": "SensBee", "external_january": "DWD"}
PEERS = {"october": "external", "external": "october", "january": "external_january", "external_january": "january"}
BUNDLE_SHA256 = "9f09098223c11878ae70db404375191d61f336e0c6db2442da80f9ff1f94a11d"

# Keep the same columns even if no station supplies a particular arm or a complete map.
SIDE_FIELDS = ("run", "candidates", "eligible", "evaluated", "lost", "failed", "fallback", "undefined_scale",
               "missing_scores", "nonfinite_scores", "source_crossed_steps", "MAE", "MASE", "hits", "steps",
               "COV80", "negative_low", "negative_median")
LEDGER_FIELDS = ("run", "line", "status", "MAE", "MASE", "scale", "COV80")
MAP_FIELDS = (*METRICS, "negative_q0.1", "negative_q0.5", "n_coverage_steps", "better", "simple_tie",
              "daily_MASE", "last_MASE", "daily_SQL", "interval_note", "direction", "ratio_daily",
              "ratio_SQL_daily", "ratio_better", "delta_MASE", "ci_low", "ci_high", "excludes_zero", "ci_low_ewc",
              "ci_high_ewc", "direction_ewc", "interval_note_ewc",
              "hits", "steps", "negative_low", "negative_median", "n_failed", "n_fallback", "n_undefined_scale")


# The snapshot id of each network: pinned for October, from the release inventory for January.
def _ids(lock: dict | None) -> dict:
    return {**{net: pin[0] for net, pin in SNAPSHOTS.items()},
            **{net: pin[0] for net, pin in (lock or {}).get("snapshots", {}).items()}}


# Build before opening any run. Context in the family key always means visible days.
def plan(task_set: str, mode: str, ids: dict | None = None) -> pd.DataFrame:
    ids = ids or _ids(None)
    family, lengths = {"solar": ("F6-S", (1, 28)), "padded": ("F6-N", (1, 7))}[mode]
    rows = []
    for sensor in tasks.set_stations(task_set):
        for day in lengths:
            base = "chronos2" if mode == "solar" else f"chronos2_new{day}"
            rows.append(dict(population=POPULATIONS[task_set], snapshot_id=ids[task_set], period="test",
                             family=family, sensor=sensor, model=base + "+stations", against=base + "+sun",
                             context=f"{day}d", against_context=f"{day}d", horizon_steps=96))
    return pd.DataFrame(rows)


# A partially computable DM test cannot reject. Its two positions remain in their Holm vectors.
# The verdict column carries the primary EWC decision, robust_superiority the former two-bandwidth decision.
def correct(manifest: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    observed = observed.copy()
    if not observed.empty:
        missing = ~np.isfinite(observed[["pvalue", "pvalue_28"]]).all(axis=1)
        observed.loc[missing, ["pvalue", "pvalue_28"]] = np.nan
    table = report.correct_families(observed, manifest)
    table["robust_superiority"] = table.bandwidth.eq("robust") & (table.get("mean_loss_difference", np.nan) < 0)
    return table


# Count hits from raw deciles. Never silently narrow the denominator to successful origins.
def coverage(forecasts: pd.DataFrame, expected: int) -> dict:
    valid = forecasts.dropna(subset=["q0.1", "q0.9", "y"])
    hits = int(((valid["q0.1"] <= valid.y) & (valid.y <= valid["q0.9"])).sum())
    return dict(hits=hits, steps=len(valid), COV80=hits / expected if expected and len(valid) == expected else np.nan,
                negative_low=int((valid["q0.1"] < 0).sum()), negative_median=int((valid["q0.5"] < 0).sum()))


# Score the full eligible intersection, disclosing exclusions and pre-sort crossings at source scope.
def _side(cell: Cell | None, origins: pd.DatetimeIndex, rows: pd.DataFrame, horizon: int) -> dict:
    if cell is None:
        return dict.fromkeys(SIDE_FIELDS, np.nan)
    forecasts = cell.forecasts[cell.forecasts.origin.isin(origins) & (cell.forecasts.step <= horizon)]
    counts = cell.counts
    return dict(run=cell.run_id, candidates=counts["candidates"], eligible=counts["valid"],
                evaluated=counts.get("evaluated", counts["valid"]), lost=counts["valid"] - len(rows),
                failed=int(rows.status.eq("failed").sum()), fallback=int(rows.status.eq("fallback").sum()),
                undefined_scale=int(rows.scale.isna().sum()), missing_scores=int(rows[list(METRICS)].isna().sum().sum()),
                nonfinite_scores=int(np.isinf(rows[list(METRICS)]).sum().sum()),
                source_crossed_steps=counts["contexts"][cell.physical]["crossed_steps"],
                MAE=rows.MAE.mean(skipna=False), MASE=rows.MASE.mean(skipna=False),
                **coverage(forecasts, len(origins) * horizon))


# Preserve both the physical row addresses and reasons for absence on either side.
def _ledger(a: Cell | None, b: Cell | None, common: pd.DatetimeIndex, horizon: int) -> list[dict]:
    ledger = []
    empty = pd.DataFrame(index=pd.DatetimeIndex([]))
    left, right = (c.prefix(horizon, c.origins) if c else empty for c in (a, b))
    for origin in left.index.union(right.index).sort_values():
        item = {"origin": origin, "paired": origin in common}
        for label, cell, rows in (("a", a, left), ("b", b, right)):
            if cell is None:
                item[f"{label}_status"] = "missing source"
                continue
            item[f"{label}_run"] = cell.run_id
            if origin in rows.index:
                for column in LEDGER_FIELDS[3:]:
                    item[f"{label}_{column}"] = rows.at[origin, column]
            item[f"{label}_line"] = int(rows.at[origin, "metric_line"]) if origin in rows.index else None
            item[f"{label}_status"] = (rows.at[origin, "status"] if origin in rows.index else cell.exclusions[origin])
        ledger.append(item)
    return ledger


# Keep the full calendar for each loss. A constant differential has no estimable DM variance.
def _dm(a: pd.Series, b: pd.Series, reason: str) -> dict:
    delta = a - b
    if not reason and not np.isfinite(delta).all():
        reason = "unpaired or failed origins"
    if not reason and (len(delta) <= report.DM_HORIZON or delta.nunique() < 2):
        reason = "insufficient or constant losses"
    if reason:
        return dict(statistic=np.nan, pvalue=np.nan, lags=np.nan, mean_loss_difference=delta.mean(skipna=False),
                    note=reason, statistic_28=np.nan, pvalue_28=np.nan, lags_28=np.nan, statistic_ewc=np.nan,
                    pvalue_ewc=np.nan, terms_ewc=np.nan, note_ewc=reason)
    result = report._dm_row(a, b, {})
    if not np.isfinite([result["statistic"], result["statistic_28"]]).all():
        result.update(pvalue=np.nan, pvalue_28=np.nan, note=result["note"] or "nonfinite statistic")
    return result


# DM uses MAE with QL secondary. MASE effects use the same pairs, with the opposite sign for gain.
def compare(a: Cell | None, b: Cell | None, formal: bool = False, horizon: int = 96) -> tuple[dict, list[dict]]:
    if horizon not in tasks.REPORT_STEPS or (formal and horizon != 96):
        raise ValueError("INVALID NEIGHBOUR COMPARISON HORIZON")
    missing = a is None or b is None
    common = pd.DatetimeIndex([]) if missing else paired([a, b])
    empty = pd.DataFrame(index=common, columns=["scale", "MAE", "MASE", "QL"], dtype=float)
    x, y = (cell.prefix(horizon, common) if cell else empty for cell in (a, b))
    if len(common) and not x.scale.equals(y.scale):
        raise ValueError("PAIRED SCALES DIFFER")
    reason = "missing source" if missing else "empty intersection" if not len(common) else ""
    row = dict(n_origins=len(common), paired_sha256=hashlib.sha256(common.asi8.astype("<i8").tobytes()).hexdigest(),
               note=reason)
    for name, cell, values in (("a", a, x), ("b", b, y)):
        row.update({name + "_" + k: v for k, v in _side(cell, common, values, horizon).items()})
    delta = x.MASE - y.MASE
    diff = delta.mean(skipna=False)
    row.update(MASE_difference=diff, gain=-diff, COV80_difference=row["a_COV80"] - row["b_COV80"],
               small=abs(diff) <= .02 if np.isfinite(diff) else None, low_day=np.nan, high_day=np.nan,
               low_block7=np.nan, high_block7=np.nan, equivalent=None, interval_note=reason or "incomplete paired MASE",
               low_ewc=np.nan, high_ewc=np.nan, equivalent_ewc=None, interval_note_ewc=reason or "missing losses")
    if len(delta) and np.isfinite(delta).all():
        _, row["low_day"], row["high_day"] = report.day_bootstrap(delta)
        try:
            _, low, high = report.block_bootstrap(delta)
            row.update(low_block7=low, high_block7=high, interval_note="")
            if formal:
                row["equivalent"] = low >= -.02 and high <= .02
        except ValueError as exc:
            if "DREW ONLY DAYS WITHOUT ORIGINS" not in str(exc):
                raise
            row["interval_note"] = str(exc)
    if not reason:
        effect = inference.ewc(x.MASE, y.MASE)
        row.update(low_ewc=effect["low"], high_ewc=effect["high"], interval_note_ewc=effect["note"])
        if formal:
            row["equivalent_ewc"] = inference.equivalent(effect["low"], effect["high"])
    if formal:
        row.update(_dm(x.MAE, y.MAE, reason))
        ql = _dm(x.QL, y.QL, reason)
        row.update(statistic_QL=ql["statistic"], pvalue_QL=ql["pvalue"], note_QL=ql["note"])
    return row, _ledger(a, b, common, horizon)


# Keep the already corrected bundle evidence under its original F6 or FX family, including coverage.
def historical_bundle(path: Path, task_set: str) -> pd.DataFrame:
    if sha256_file(path) != BUNDLE_SHA256:
        raise ValueError("HISTORICAL BUNDLE LOCK MISMATCH")
    table = pd.read_csv(path, float_precision="round_trip")
    return table[(table.population == POPULATIONS[task_set]) & table.contrast.isin(["FX12", "FX13"])]


# Both absolute margins are inclusive. An absent pair or failed prediction cannot pass.
def gate_cell(mase: float, cov: float, count: int, failed: int) -> str:
    if not count or failed or not np.isfinite([mase, cov]).all():
        return "incomplete"
    return "pass" if abs(mase) <= .02 and abs(cov) <= .03 else "fail"


# Long-versus-short interpretation requires simultaneous passage across both networks.
def gate_verdict(rows: list[dict]) -> str:
    required = {(s, d) for net in POPULATIONS for s in tasks.set_stations(net) for d in SHORT_TARGET_DAYS}
    keys = {(r["sensor"], r["days"]) for r in rows}
    if len(keys) != len(rows) or not keys <= required:
        raise ValueError("DUPLICATE OR UNEXPECTED GATE CELL")
    if keys != required or any(r["verdict"] == "incomplete" for r in rows):
        return "incomplete"
    return "pass" if all(r["verdict"] == "pass" for r in rows) else "fail"


# Only the two prescribed lengths enter each family. No DM tests for descriptive comparisons.
def contrasts(task_set: str, mode: str, gate: str | None, ids: dict | None = None) -> list[dict]:
    ids = ids or _ids(None)
    formal = plan(task_set, mode, ids).to_dict("records")
    if mode == "solar":
        return formal
    rows = []
    for sensor in tasks.set_stations(task_set):
        for day in SHORT_TARGET_DAYS:
            base = f"chronos2_new{day}"
            key = dict(population=POPULATIONS[task_set], snapshot_id=ids[task_set], period="test",
                       sensor=sensor, model=base + "+stations", context=f"{day}d", against_context=f"{day}d",
                       horizon_steps=96, family="")
            if day not in (1, 7):
                rows.append(dict(key, against=base + "+sun"))
            if gate == "pass":
                rows.append(dict(key, against="chronos2+stations"))
    return formal + rows


# Resolve visible days to a physical source without removing a missing arm from the roster.
def _comparison(cells: dict, key: dict, ledger: list[dict]) -> dict:
    day = int(key["context"][:-1])
    a, b = [cells.get((key["sensor"], key[k], day)) for k in ("model", "against")]
    row, addresses = compare(a, b, formal=key["family"] in ("F6-S", "F6-N"), horizon=key["horizon_steps"])
    ledger.extend({**key, **entry} for entry in addresses)
    return {**key, **row}


# Use only the same-day ordinary plain source, never the M-wide intersection.
def gate_table(inputs: dict, ledger: list[dict], ids: dict | None = None) -> list[dict]:
    ids = ids or _ids(None)
    rows = []
    for net, cells in inputs.items():
        for sensor in tasks.set_stations(net):
            for day in SHORT_TARGET_DAYS:
                key = dict(population=POPULATIONS[net], snapshot_id=ids[net], period="test",
                           sensor=sensor, model=f"chronos2_new{day}", against="chronos2", context=f"{day}d",
                           against_context=f"{day}d", horizon_steps=96, family="Gate P", days=day)
                row = _comparison(cells, key, ledger)
                del row["equivalent"], row["equivalent_ewc"]  # Operational margins do not establish statistical equivalence.
                failed = row["a_failed"] + row["b_failed"]
                row["verdict"] = gate_cell(row["MASE_difference"], row["COV80_difference"], row["n_origins"], failed)
                rows.append(row)
    return rows


# Keep one denominator for all three arms, eight lengths and both simple references at this station.
def padded_map(task_set: str, cells: dict) -> pd.DataFrame:
    rows = []
    arms = [(f"chronos2_new{d}{suffix}", d) for d in SHORT_TARGET_DAYS for suffix in ("", "+sun", "+stations")]
    for sensor in tasks.set_stations(task_set):
        required = [cells.get((sensor, *key)) for key in [*arms, *onboarding.REFERENCES]]
        complete = all(required)
        common = paired(required) if complete else pd.DatetimeIndex([])
        daily, last = required[-2:]
        for (model, day), cell in zip(arms, required):
            identity = dict(group=POPULATIONS[task_set], sensor=sensor, model=model, days=day, context="28d",
                            run_id=cell.run_id if cell else None, n_origins=len(common),
                            n_eligible=len(cell.origins) if cell else 0,
                            paired_sha256=hashlib.sha256(common.asi8.astype("<i8").tobytes()).hexdigest())
            for h in tasks.REPORT_STEPS:
                row = dict(identity, horizon_steps=h, note="", **dict.fromkeys(MAP_FIELDS, np.nan))
                if not len(common):
                    reason = "missing source" if not complete else "empty intersection"
                    rows.append(dict(row, note=reason, interval_note=reason, hits=0, steps=0, n_coverage_steps=0))
                    continue
                own, ref, naive = [c.metrics[c.metrics.origin.isin(common)] for c in (cell, daily, last)]
                forecasts = cell.forecasts[cell.forecasts.origin.isin(common)]
                scores = onboarding._score(own, ref, naive, False, None, forecasts, h)
                counts = coverage(forecasts[forecasts.step <= h], h * len(common))
                if counts["steps"] != h * len(common):
                    scores.update({"negative_q0.1": np.nan, "negative_q0.5": np.nan, "note": "incomplete forecasts"})
                prefix = cell.prefix(h, common)
                scores.update(counts)
                scores.update(n_coverage_steps=counts["steps"], n_failed=int(prefix.status.eq("failed").sum()),
                              n_fallback=int(prefix.status.eq("fallback").sum()),
                              n_undefined_scale=int(prefix.scale.isna().sum()))
                rows.append({**row, **scores})
    table = pd.DataFrame(rows)
    onboarding._skills(table)
    return table


# Original scope counts are separate from paired counts. Exclusions retain their timestamps and reasons.
def _failures(cells: dict) -> list[dict]:
    rows = []
    for (sensor, model, day), cell in sorted(cells.items()):
        origins = cell.origins
        row = _side(cell, origins, cell.prefix(96, origins), 96)
        excluded = {o.isoformat(): reason for o, reason in cell.exclusions.items()}
        rows.append(dict(row, sensor=sensor, model=model, days=day, context=cell.physical,
                         exclusions=json.dumps(excluded, sort_keys=True)))
    return rows


# Describe coverage on each row's own pairs, retaining valid step counts even for incomplete arms.
def _coverage_text(control: str, b: float, b_steps: float, model: str, a: float, a_steps: float) -> str:
    # Missing coverage can coexist with a known partial denominator.
    def arm(name: str, value: float, steps: float) -> str:
        rate = f"{value:.1%}" if np.isfinite(value) else "unavailable"
        count = f"{steps:.0f} steps" if np.isfinite(steps) else "step count unavailable"
        return f"{rate} for {name} ({count})"

    before, after = arm(control, b, b_steps), arm(model, a, a_steps)
    if not np.isfinite([a, b]).all():
        return f"Raw COV80 change unavailable · {before} · {after}"
    direction = "fell" if a < b else "rose" if a > b else "was unchanged"
    return f"Raw COV80 {direction} from {before} to {after}"


# Preserve both judgments. No interpretation of the original bundle as an isolated neighbour effect.
def _summary(tables: dict, gate: str | None, later: bool = False) -> str:
    lines = ["# January neighbour controls" if later else "# October neighbour controls", "",
             "Replay on established weather stations, on the January period." if later else
             "Exploratory replay on established weather stations.",
             "Both networks cover the same region and weeks. Older station exposure and original cache identity "
             "remain uncertain. Past neighbours can carry older values into the input window.",
             "DWD attribution — Based on data from Deutscher Wetterdienst, averaged over individual values (CC BY 4.0).",
             "MAE uses the paired two-sided equal-weighted cosine (EWC) test with separate Holm corrections. Robust "
             "superiority requires lower MAE and rejection. Non-rejection cannot establish equality. The former DM "
             "tests at two bandwidths and the seven-day block interval stay in the tables as sensitivity checks.",
             "QL is a secondary DM test outside the MAE corrections. In F6-S and F6-N, negative MASE differences "
             "favour the stations arm over sun. Gain reverses that sign. For these family comparisons, practical "
             "equivalence requires the whole EWC interval within ±0.02 MASE.", ""]
    if gate is None:
        lines += ["The historical F6 and FX bundle includes sun and time. Only F6-S tests the incremental "
                  "neighbour contribution. Keep the original correction scopes and claim 5.", ""]
        for r in tables["bundle.csv"].itertuples() if "bundle.csv" in tables else ():
            cov = _coverage_text("plain Chronos-2", r.B_COV80, r.B_steps, "stations", r.A_COV80, r.A_steps)
            lines.append(f"- {r.family} ({r.family_size}) · {r.sensor} · {r.context} · {r.n_origins} pairs · "
                         f"{r.strength}, {r.bandwidth} · {cov}")
    else:
        lines += [f"Gate P across both networks — {gate}.",
                  "Gate P differences are padded plain minus same-length ordinary plain.",
                  "Only the padded comparisons are interpretable unless all 48 cells pass. Ordinary short "
                  "contexts can carry in older observations. Passage does not establish equivalence.",
                  "The map uses every padded recipe and both references on one calendar per station.",
                  "These simulations are outside the operating rule. No padded crossover is estimated.", ""]
    for r in tables["families.csv"].itertuples():
        verdict = getattr(r, "verdict", "incomplete")
        prefix = "padded " if r.family == "F6-N" else ""
        cov = _coverage_text(prefix + "sun", r.b_COV80, r.b_steps, prefix + "stations", r.a_COV80, r.a_steps)
        effect = f"{r.MASE_difference:.6g}" if np.isfinite(r.MASE_difference) else "unavailable"
        lines.append(f"- {r.family} · {r.sensor} · {r.context} · {r.n_origins} pairs · {verdict} · "
                     f"MASE difference {effect} · {cov}")
    return "\n".join(lines) + "\n"


# Read both networks for a padded build. The peer never enters the selected population's Holm correction.
def build(run_dirs: list[Path], out: Path, snapshot: Path, task_set: str, mode: str,
          bundle: Path | None = None, peer_snapshot: Path | None = None, padded_lock: Path | None = None,
          outages: Path | None = None, peer_outages: Path | None = None) -> Path:
    later = task_set in tasks.LATER_SETS
    lock = json.loads(padded_lock.read_bytes()) if padded_lock is not None else None
    ids = _ids(lock)
    if later and (lock is None or outages is None or task_set not in ids):
        raise ValueError("JANUARY NEIGHBOURS REQUIRE A RELEASE INVENTORY WITH THE SNAPSHOT AND AN OUTAGE FILE")
    manifests = {task_set: plan(task_set, mode, ids)}
    snapshots, outage_files = {task_set: snapshot}, {task_set: outages}
    if mode == "padded":
        if peer_snapshot is None or padded_lock is None or bundle is not None:
            raise ValueError("PADDED MODE REQUIRES BOTH SNAPSHOTS AND A RELEASE LOCK")
        peer = PEERS[task_set]
        if later and (peer_outages is None or peer not in ids):
            raise ValueError("JANUARY PADDED MODE REQUIRES BOTH NETWORKS' SNAPSHOTS AND OUTAGE FILES")
        snapshots[peer], outage_files[peer] = peer_snapshot, peer_outages
        manifests[peer] = plan(peer, mode, ids)
    elif peer_snapshot is not None or later == (bundle is not None) or (not later and padded_lock is not None):
        raise ValueError("SOLAR MODE REQUIRES THE HISTORICAL BUNDLE ONLY")
    manifest = pd.concat(list(manifests.values()), ignore_index=True)
    plan_hash = hashlib.sha256(manifest.to_csv(index=False).encode()).hexdigest()
    groups = {net: [] for net in snapshots}
    if not run_dirs:
        raise ValueError("NO RUNS")
    for path in run_dirs:
        record = json.loads((path / "run.json").read_bytes())
        net = record.get("task_set", "october")
        if net not in groups or (mode == "solar" and record["model"] not in ("chronos2+stations", "chronos2+sun")):
            raise ValueError("WRONG NEIGHBOUR SOURCE SCOPE")
        groups[net].append(path)
    inputs, sources = {}, {}
    for net, paths in groups.items():
        if later:
            outage_files[net] = tasks.read_outages(outage_files[net])
        extra = (outage_files[net],) if later else ()
        inputs[net], original = load_inputs(paths, snapshots[net], net, lock, *extra)
        if sources.keys() & original.keys():
            raise ValueError("DUPLICATE SOURCE ID")
        sources.update(original)
    listed = {k for k, v in sources.items() if later or v["model"].startswith("chronos2_new")}
    if lock is not None and set(lock["runs"]) != listed:
        raise ValueError("PADDED INVENTORY MISMATCH")
    tables = {"family_manifest.csv": manifest}
    ledger, comparisons, families, failures = [], [], [], []
    gate = None
    if mode == "padded":
        rows = gate_table(inputs, ledger, ids)
        gate = gate_verdict(rows)
        tables["gate_p.csv"] = pd.DataFrame(rows).assign(overall=gate)
        tables["map.csv"] = pd.concat([padded_map(net, cells) for net, cells in inputs.items()])
    elif not later:  # the January F6 and FX rows are in the main and the external report
        tables["bundle.csv"] = historical_bundle(bundle, task_set)
    for net, cells in inputs.items():
        rows = []
        for key in contrasts(net, mode, gate, ids):
            for h in tasks.REPORT_STEPS:
                prefix = dict(key, horizon_steps=h, family=key["family"] if h == 96 else "")
                rows.append(_comparison(cells, prefix, ledger))
        comparisons.extend(rows)
        formal = pd.DataFrame([row for row in rows if row["family"]])
        families.append(correct(manifests[net], formal))
        failures.extend(dict(row, population=POPULATIONS[net]) for row in _failures(cells))
    address_columns = [*manifest.columns, *(["days"] if mode == "padded" else []), "origin", "paired",
                       *(f"{arm}_{field}" for arm in ("a", "b") for field in LEDGER_FIELDS)]
    tables.update({"families.csv": pd.concat(families), "comparisons.csv": pd.DataFrame(comparisons),
                   "failures.csv": pd.DataFrame(failures), "pairing.csv": pd.DataFrame(ledger, columns=address_columns)})
    summary = _summary(tables, gate, later)
    directory = out / datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%S%fZ_neighbours")
    directory.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        table.to_csv(directory / name, index=False)
    (directory / "summary.md").write_text(summary)
    outputs = {p.name: sha256_file(p) for p in directory.iterdir()}
    if outputs["family_manifest.csv"] != plan_hash:
        raise ValueError("FAMILY PLAN CHANGED")
    meta = dict(mode=mode, task_sets=list(inputs), code=git_state(), sources=sources, outputs=outputs, gate_p=gate,
                bundle_sha256=BUNDLE_SHA256 if bundle else None,
                padded_lock_sha256=sha256_file(padded_lock) if padded_lock else None,
                snapshots={net: lock["snapshots"][net] if later else SNAPSHOTS[net] for net in inputs},
                outages={net: file.sha256 for net, file in outage_files.items() if file is not None},
                plan_sha256=plan_hash, block_days=report.BLOCK_DAYS, samples=report.BOOTSTRAP_SAMPLES,
                seed=report.BOOTSTRAP_SEED, alpha=report.ALPHA, horizon=report.DM_HORIZON,
                primary_test="ewc", ewc_scale=inference.EWC_SCALE, ewc_level=inference.EWC_LEVEL,
                long_lags=report.DM_LONG_LAGS, dm_lags="max(3, ceil(n^(1/3)))", timezone=report.BERLIN)
    (directory / "report.json").write_text(json.dumps(meta, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return directory
