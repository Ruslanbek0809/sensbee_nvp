# End-to-end tests of scripts/feedback_bands.py on the period after the October snapshot (--period january), with two
# synthetic snapshots of two stations and a hall. The later one ends on 16 November 2026 to keep the runs short.
# The hall has an outage in the season before, without a date of knowledge, and a dated one in the later period.

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from benchmark import bands, feedback_replay as fr, feedback_report as report, runner, tasks
from benchmark.models.mask_models import recent_mask_forecaster
from benchmark.snapshot import load_snapshot, sha256_file, write_raw_csv
from scripts import feedback_bands as cli
from tests.benchmark.test_feedback_cli import CLEAN, authorization, decision, generate, run

OCTOBER, UNTIL = pd.Timestamp("2026-10-01"), pd.Timestamp("2026-11-16")
OLD = ("2026-03-28 08:30", "2026-03-29 15:00")
NEW = ("2026-10-20 08:30", "2026-10-21 15:00")
OPENED, CLOSED, REOPENED = "2026-01-10", "2026-05-17", "2026-09-05"


# Raw rows of 2026 up to 16 November. The hall is closed on Mondays and silent during its outages.
def frames_2026() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(11)
    times = pd.date_range("2026-01-01", UNTIL, freq="15min", inclusive="left")
    slot = (times.hour * 4 + times.minute // 15).to_numpy()
    out = {name: pd.DataFrame({"created_at": times, "temperature": 10 + shift + 5 * np.sin(slot * 2 * np.pi / 96)
                               + rng.normal(0, 1, len(times))})
           for name, shift in (("AAA_STATION", 0.0), ("BBB_STATION", 1.5))}
    season = ((times >= OPENED) & (times < CLOSED)) | (times >= REOPENED)
    is_open = season & (times.weekday != 0) & (slot >= 28) & (slot < 76)
    for start, end in (OLD, NEW):
        is_open &= ~((times >= start) & (times < end))
    visitors = np.where(is_open, np.maximum(1, np.round(20 + rng.normal(0, 6, len(times)))), 0.0)
    keep = is_open | (np.arange(len(times)) == 0)
    out["HALL"] = pd.DataFrame({"created_at": times[keep], "visitors_total": visitors[keep]})
    return out


# Writes a snapshot of the frames up to `until`.
def snapshot(folder: Path, frames: dict[str, pd.DataFrame], until: pd.Timestamp) -> Path:
    sensors = {}
    for name, frame in frames.items():
        digest = write_raw_csv(frame[frame["created_at"] < until], folder / f"raw/{name}.csv.gz")
        sensors[name] = {"file": f"raw/{name}.csv.gz", "sha256": digest}
    (folder / "manifest.json").write_text(json.dumps(
        {"snapshot_id": folder.name, "until": until.strftime("%Y-%m-%dT%H:%M:%S"), "sensors": sensors}))
    return folder


# An outage or availability file with the given entries for the hall.
def outages(path: Path, snapshot_id: str, *entries: dict) -> Path:
    base = {"sensors": ["HALL"], "reason": "stream silent", "evidence": "synthetic log"}
    path.write_text(json.dumps({"snapshot_id": snapshot_id, "outages": [{**base, **e} for e in entries]}))
    return path


# Both snapshots, the locked selection, both October replays, and generation and both replays of the later period.
@pytest.fixture(scope="module")
def later(feedback_files, tmp_path_factory) -> SimpleNamespace:
    root, base = tmp_path_factory.mktemp("later"), feedback_files
    dates = {"known_at": None, "end_known_at": None}
    old, new = ({"start": s, "end": e} for s, e in (OLD, NEW))
    known = {**new, "known_at": "2026-10-20 17:00", "end_known_at": "2026-10-21 16:00"}
    roster = {name: tasks.SensorTask("temperature", "AVG", "regular", "2026-09-17", "2026-10-01")
              for name in ("AAA_STATION", "BBB_STATION")}
    roster["HALL"] = tasks.SensorTask("visitors_total", "MAX", "visitors", "2026-03-19", "2026-04-02", ((*OLD, "silent"),))
    frames = frames_2026()
    first, second = snapshot(root / "sensbee-2026-10-01", frames, OCTOBER), snapshot(root / "sensbee-2026-11-16", frames, UNTIL)
    mask, mask_params = recent_mask_forecaster(lambda: (base.double, base.params), 0.3, "chronos2")
    recipes = {"chronos2": (base.double, None, base.params), fr.STATIONS: (base.double, "stations", base.params),
               fr.MASK: (mask, None, mask_params)}

    def world(folder: Path, file: Path) -> SimpleNamespace:
        return SimpleNamespace(**{**vars(base), "snapshot": folder, "availability": file})

    a = world(first, outages(root / "availability_a.json", first.name, {**old, **dates}))
    b = world(second, outages(root / "availability_b.json", second.name, {**old, **dates}, known))
    listed = outages(root / "outages.json", second.name, new)
    with (patch.object(tasks, "TASKS", roster), patch.object(bands, "FIT_GRID", np.round(np.arange(10, 31) / 10, 2)),
          patch.object(runner, "git_state", autospec=True, return_value=CLEAN)):
        entries = []
        for period in ("validation", "test", fr.LATER):
            is_later = period == fr.LATER
            folder = second if is_later else first
            own = tasks.task_set("january", second, listed)[0] if is_later else roster
            for recipe, (model, inputs, params) in recipes.items():
                kind = {fr.STATIONS: "regular", fr.MASK: "visitors"}.get(recipe)
                extra = {"task_set": "january", "outages": listed} if is_later else {}
                run_id = f"{period}_{recipe}"
                runner.run(model, recipe, folder, root / "results", tasks={k: t for k, t in own.items() if kind in (None, t.kind)},
                           period="test" if is_later else period, context_days=(28,), run_id=run_id, model_params=params,
                           covariates=inputs, **extra)
                files = {f: sha256_file(root / "results" / run_id / f)
                         for f in ("run.json", "metrics.csv", "origins.csv", "forecasts.csv.gz")}
                entries.append({"recipe": recipe, "period": period, "run": run_id, "files": files})
        sources = root / "sources.json"
        sources.write_text(json.dumps({"runs": entries}))
        stored = ("--sources", sources, "--results", root / "results")
        early = generate(a, root / "early", "--period", "validation", "--authorization", authorization(a, root / "a1.json"))
        picks = run(a, root / "picks", "--select", "--trajectory", "causal", "--availability", a.availability, "--causal", early)
        bench = run(a, root / "bench", "--select", "--trajectory", "benchmark", *stored)
        hashes = {"selection_sha256": sha256_file(picks / "selection.json"), "benchmark_sums_sha256": sha256_file(bench / "SHA256SUMS")}
        locked = ("--selection", picks, "--approval", decision(root / "approval_a.json", **hashes))
        october = generate(a, root / "october", "--period", "test", *locked, "--authorization",
                           authorization(a, root / "a2.json", period="test"))
        ends = {"causal": run(a, root / "end_causal", "--replay", "--trajectory", "causal", "--availability", a.availability,
                              "--causal", october, *locked),
                "benchmark": run(a, root / "end_benchmark", "--replay", "--trajectory", "benchmark", *stored, "--states", bench, *locked)}
        hashes |= {f"october_{name}_sums_sha256": sha256_file(folder / "SHA256SUMS") for name, folder in ends.items()}
        approval = decision(root / "approval_b.json", **hashes)
        shared = ("--period", "january", "--previous-snapshot", first, "--outages", listed, "--selection", picks, "--approval", approval)
        made = generate(b, root / "made", *shared, "--authorization", authorization(b, root / "a3.json", period="january"))
        causal = ("--replay", "--trajectory", "causal", "--availability", b.availability, "--causal", made, *shared,
                  "--continues", ends["causal"])
        benchmark = ("--replay", "--trajectory", "benchmark", *stored, *shared, "--continues", ends["benchmark"])
        replayed = {"causal": run(b, root / "causal", *causal), "benchmark": run(b, root / "benchmark", *benchmark)}
    return SimpleNamespace(root=root, a=a, b=b, roster=roster, first=first, second=second, listed=listed, picks=picks, hashes=hashes,
                           ends=ends, made=made, shared=shared, causal=causal, benchmark=benchmark,
                           replayed=replayed, frames=frames, old=old, new=new, dates=dates, known=known)


@pytest.fixture(autouse=True)
def own_tasks(later, monkeypatch):
    monkeypatch.setattr(tasks, "TASKS", later.roster)
    monkeypatch.setattr(bands, "FIT_GRID", np.round(np.arange(10, 31) / 10, 2))


# One table of a replay folder, for one recipe and sensor.
def table(folder: Path, name: str, sensor: str, recipe: str = "chronos2") -> pd.DataFrame:
    rows = pd.read_csv(folder / name, parse_dates=[c for c in ("issue", "time") if c in pd.read_csv(folder / name, nrows=0)],
                       low_memory=False)
    return rows[(rows["sensor"] == sensor) & (rows["recipe"] == recipe)]


# The final position of one sensor and recipe in a replay folder.
def ending(folder: Path, sensor: str, recipe: str = "chronos2") -> dict:
    return json.loads((folder / f"state/{sensor}__{recipe}.json").read_text())["position"]


# October and the later period in two commands end exactly where one replay over both ends, waiting steps included.
def test_weather_goes_on_as_if_never_interrupted(later):
    feed = fr.Feed(load_snapshot(later.second), "AAA_STATION", later.roster["AAA_STATION"], "chronos2")
    saved = fr.resume(later.picks / "state/AAA_STATION__chronos2.json", {})
    picks = json.loads((later.picks / "selection.json").read_text())["recipes"]["chronos2"]["picks"]
    start = fr.keep_arms(saved, list(report.roles(picks).values()))
    availability = fr.load_availability(later.b.availability, later.second.name)
    whole, _ = fr.replay(start, pd.Timestamp("2026-09-17"), UNTIL, *fr.causal(feed, "chronos2", availability),
                         lambda issue, inputs: (later.b.double([inputs.context], 96, tasks.QUANTILE_LEVELS, 0)[0][0], "ok"))
    end = ending(later.replayed["causal"], "AAA_STATION")
    assert fr.canonical({k: v for k, v in fr.encode_position(whole).items() if k != "identity"}) == fr.canonical(
        {k: v for k, v in end.items() if k != "identity"})
    assert end["identity"]["snapshot_manifest_sha256"] == sha256_file(later.second / "manifest.json")


# The hall starts at the fixed factors in both histories, 28 days after its reopening, and nothing older reaches it.
@pytest.mark.parametrize("history", fr.TRAJECTORIES)
def test_a_new_hall_season_starts_anew(later, history):
    before = ending(later.ends[history], "HALL")
    assert any(s["factors"] != [1.2] for name, s in before["states"].items() if name.startswith("online:"))
    rows = table(later.replayed[history], "trajectory.csv", "HALL")
    assert rows["time"].min() == pd.Timestamp("2026-10-03") and set(rows[rows["time"] == rows["time"].min()]["prior"]) <= {1.0, 1.2}
    assert table(later.replayed[history], "contributions.csv.gz", "HALL")["issue"].min() >= pd.Timestamp("2026-10-03")
    scope = json.loads((later.replayed[history] / "scope.json").read_text())
    assert {k: v["carried"] for k, v in scope["starting_states"].items() if k.endswith("__chronos2.json")} == {
        "AAA_STATION__chronos2.json": True, "BBB_STATION__chronos2.json": True, "HALL__chronos2.json": False}


# The undated outage stops the hall for the rest of its own season, up to 1 June and not beyond.
def test_an_undated_outage_ends_with_its_season(later):
    assert set(table(later.ends["causal"], "issues.csv", "HALL").query("issue > '2026-03-28 08:30'")["outcome"]) == {"blocked"}
    facts = fr.load_availability(later.b.availability, later.second.name)
    assert facts.unresolved("HALL", pd.Timestamp("2026-05-31 18:00")) and not facts.unresolved("HALL", pd.Timestamp("2026-06-01"))
    assert "blocked" not in set(table(later.replayed["causal"], "issues.csv", "HALL")["outcome"])
    station = fr.Availability((fr.Outage("AAA_STATION", *map(pd.Timestamp, OLD), None, None),), "")
    assert station.unresolved("AAA_STATION", UNTIL)


# The dated outage acts from the time it was known. The last forecasts are issued but not scored.
def test_the_later_outage_and_the_end_of_the_data(later):
    rows = table(later.replayed["causal"], "issues.csv", "HALL").set_index("issue")
    assert rows.loc["2026-10-20 12:00", "outcome"] == "issued" and rows.loc["2026-10-20 18:00", "reason"] == "known_outage"
    assert rows.loc["2026-10-23 00:00", "outcome"] == "issued"
    scores = table(later.replayed["causal"], "origin_scores.csv.gz", "HALL").groupby("issue")["status"].agg(set)
    assert scores["2026-10-19 18:00"] == {"incomplete"} and scores["2026-11-15 18:00"] == {"censored"}


# Only the causal history can confirm claim 6b, with the evidence of this period. Claim 6 comes from the benchmark one.
def test_the_later_period_is_the_confirmatory_one(later):
    claims = {k: pd.read_csv(v / "claim_components.csv") for k, v in later.replayed.items()}
    assert set(claims["causal"]["claim"].astype(str)) == {"6b"} and set(claims["benchmark"]["claim"].astype(str)) == {"6"}
    assert "exploratory period" not in set(claims["causal"]["limitations"]) and claims["causal"]["limitations"].isna().all()
    assert set(claims["causal"]["verdict"].iloc[:-1]) <= {"supported", "contrary"}
    supported = (claims["causal"]["verdict"].iloc[:-1] == "supported").all()
    assert claims["causal"]["verdict"].iloc[-1] == ("confirmed" if supported else "not confirmed")
    assert json.loads((later.replayed["causal"] / "scope.json").read_text())["status"] == "confirmatory"
    october = pd.read_csv(later.ends["causal"] / "claim_components.csv").iloc[-1]
    assert october["verdict"] == "not confirmed" and october["limitations"] == "exploratory period"


# A hall that has not reopened or whose window is too short is named, its components stay incomplete, claim 6b is not
# confirmed, and the stations are still judged. Here the minimum length is raised above the hall's 44 days.
def test_a_missing_hall_leaves_its_components_incomplete(later, tmp_path, monkeypatch):
    frames = {**later.frames, "HALL": later.frames["HALL"].query("created_at < '2026-06-01'")}
    closed = snapshot(tmp_path / "sensbee-2026-11-16", frames, UNTIL)
    found, absent = fr.later_tasks(closed, tasks.read_outages(later.listed), load_snapshot(closed))
    assert set(found) == {"AAA_STATION", "BBB_STATION"} and absent == {"HALL": "not reopened"}
    monkeypatch.setattr(tasks, "MIN_WINDOW_DAYS", 60)
    made = generate(later.b, tmp_path / "made", *later.shared, "--authorization",
                    authorization(later.b, tmp_path / "a.json", period="january"))
    options = [str(o) for o in later.causal]
    options[options.index("--causal") + 1] = str(made)
    folder = run(later.b, tmp_path / "causal", *options)
    assert json.loads((folder / "scope.json").read_text())["absent"] == {"HALL": "too short"}
    claims = pd.read_csv(folder / "claim_components.csv")
    halls, stations = (claims[claims["type"] == kind] for kind in ("visitors", "regular"))
    assert set(halls["verdict"]) == {"incomplete"} and halls["limitations"].str.contains("HALL: 0 of 4 weeks").all()
    assert set(stations["verdict"]) <= {"supported", "contrary"} and len(stations) == 6
    assert claims["verdict"].iloc[-1] == "not confirmed"


# One value, one missing row or one extra copy before 1 October is a revision. A new row after it is not.
@pytest.mark.parametrize("change", ["value", "missing", "twice", "hall", None])
def test_revised_history_stops_the_command(later, tmp_path, change):
    frames = {name: frame.copy() for name, frame in later.frames.items()}
    own = frames["BBB_STATION"]
    row = own.index[own["created_at"] == "2026-02-02 10:00"][0]
    if change == "value":
        own.loc[row, "temperature"] += 0.1
    elif change == "missing":
        frames["BBB_STATION"] = own.drop(row)
    elif change == "twice":
        frames["BBB_STATION"] = pd.concat([own, own.loc[[row]]]).sort_values("created_at")
    elif change == "hall":
        frames["HALL"].loc[frames["HALL"]["created_at"] == "2026-02-03 10:00", "visitors_total"] += 1
    else:
        own.loc[own["created_at"] == "2026-10-01", "temperature"] += 0.1
    revised = SimpleNamespace(**{**vars(later.b), "snapshot": snapshot(tmp_path / "sensbee-2026-11-16", frames, UNTIL)})
    with pytest.raises(ValueError, match={"hall": "ROWS OF HALL", None: "NOT THE NEEDED generate_causal"}.get(
            change, "ROWS OF BBB_STATION")):
        run(revised, tmp_path / "no", *later.causal)


# Each outage must be in both files: leaving it out of either would hide it from the forecasts or from the scores.
@pytest.mark.parametrize("missing", ["availability", "outages"])
def test_both_outage_files_must_agree(later, tmp_path, missing):
    options = [str(o) for o in later.causal]
    if missing == "availability":
        path = outages(tmp_path / "x.json", later.second.name, {**later.old, **later.dates})
    else:
        path = outages(tmp_path / "x.json", later.second.name)
    options[options.index(f"--{missing}") + 1] = str(path)
    with pytest.raises(ValueError, match="AVAILABILITY FILE DIFFER"):
        run(later.b, tmp_path / "no", *options)


# Forecasts belong to the outage file they were made with, even when another file names the same outages.
@pytest.mark.parametrize("history", fr.TRAJECTORIES)
def test_forecasts_need_their_own_outage_file(later, tmp_path, history):
    options = [str(o) for o in (later.causal if history == "causal" else later.benchmark)]
    options[options.index("--outages") + 1] = str(outages(tmp_path / "x.json", later.second.name, {**later.new, "reason": "other"}))
    with pytest.raises(ValueError, match="NOT THE NEEDED generate_causal|DOES NOT MATCH THE RUN"):
        run(later.b, tmp_path / "no", *options)


# The starting states are the approved ones of the same history's October replay.
@pytest.mark.parametrize("damage", ["hash", "benchmark hash", "history", "october"])
def test_only_the_approved_october_states_start_it(later, tmp_path, damage):
    options = [str(o) for o in (later.benchmark if damage == "benchmark hash" else later.causal)]
    hashes = dict(later.hashes)
    if damage == "history":
        options[options.index("--continues") + 1] = str(later.ends["benchmark"])
        hashes["october_causal_sums_sha256"] = hashes["october_benchmark_sums_sha256"]  # approved by mistake
    elif damage == "hash":
        hashes["october_causal_sums_sha256"] = "0" * 64
    elif damage == "benchmark hash":
        hashes["october_benchmark_sums_sha256"] = "0" * 64
    else:  # the approval of the October replay itself
        hashes = {k: v for k, v in hashes.items() if not k.startswith("october")}
    options[options.index("--approval") + 1] = str(decision(tmp_path / "approval.json", **hashes))
    with pytest.raises(ValueError, match="OTHER OCTOBER STATES|NOT THE NEEDED replay|NEEDS EXACTLY"):
        run(later.b, tmp_path / "no", *options)


# The period names every input it lacks, and choosing settings on it is not possible.
def test_the_later_period_needs_all_its_inputs(tmp_path, capsys):
    common = ("--trajectory", "causal", "--snapshot", "s", "--out", str(tmp_path / "o"), "--availability", "a", "--causal", "c")
    for mode, wanted in (("--replay", "'continues', 'outages', 'period', 'previous_snapshot', 'selection'"),
                         ("--select", "['availability', 'causal', 'trajectory']")):
        with pytest.raises(SystemExit):
            cli.parse([mode, "--period", "january", *common])
        assert wanted in capsys.readouterr().err


# The first three days of 2027 belong to the last ISO week of 2026.
def test_the_turn_of_the_year_is_one_week():
    assert report.weeks(pd.DatetimeIndex(["2026-12-28", "2027-01-01", "2027-01-03 18:00", "2027-01-03 23:00"])) == [
        "2026-W53", "2026-W53", "2026-W53", "2027-W01"]
