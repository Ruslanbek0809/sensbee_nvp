# End-to-end tests of scripts/feedback_bands.py on the synthetic snapshot and stored runs of conftest.py. The model is a
# double: the only patched parts are the loading of Chronos-2 and the git state.

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from benchmark import bands, feedback_report as report, tasks
from benchmark.snapshot import PROJECT_ROOT, sha256_file
from scripts import feedback_bands as cli

CLEAN = {"repo": "sensbee_nvp", "commit": "b" * 40, "dirty": False}
SIGNED = {"approved_by": "owner", "approved_on": "2026-12-26"}


# The rolling fits on a grid of 0.1 instead of 0.01: they take most of the time and test_feedback.py checks them.
@pytest.fixture(scope="module", autouse=True)
def coarse_fits():
    with patch.object(bands, "FIT_GRID", np.round(np.arange(10, 31) / 10, 2)):
        yield


# Runs the script with the world's snapshot.
def run(world, out: Path, *options) -> Path:
    return cli.main([*(str(o) for o in options), "--snapshot", str(world.snapshot), "--out", str(out)])


# An owner's decision file.
def decision(path: Path, **fields) -> Path:
    path.write_text(json.dumps({**SIGNED, **fields}))
    return path


# The authorization that fits the world and the clean commit.
def authorization(world, path: Path, **change) -> Path:
    return decision(path, **{"period": "validation", "commit": CLEAN["commit"], "numerical_path": "single-origin",
                             "max_issues": 2000, "availability_sha256": sha256_file(world.availability),
                             "snapshot_manifest_sha256": sha256_file(world.snapshot / "manifest.json"), **change})


# The double in the place of the loaded model.
def doubles(world):
    model = {"params": world.params, "mask": world.mask_params, "weights_sha256": cli.WEIGHTS_SHA256, "versions": {}}
    forecasters = {"chronos2": world.double, "chronos2+stations": world.double, world.recent: world.mask}
    return patch.object(cli, "build_forecasters", autospec=True, return_value=(forecasters, model))


# Generation without a model, on a clean commit and offline.
def generate(world, out: Path, *options) -> Path:
    with (doubles(world), patch.object(cli, "git_state", autospec=True, return_value=CLEAN),
          patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"})):
        return run(world, out, "--generate-causal", "--availability", world.availability, *options)


# The whole causal chain and the benchmark selections, built once: generate and select on validation, approve, generate and
# replay the test period.
@pytest.fixture(scope="module")
def chain(coarse_fits, feedback_files, tmp_path_factory) -> SimpleNamespace:
    world, root = feedback_files, tmp_path_factory.mktemp("chain")
    stored = ("--sources", world.sources, "--results", world.results)
    with patch.object(tasks, "TASKS", world.roster):
        early = generate(world, root / "early", "--period", "validation", "--authorization",
                         authorization(world, root / "a1.json"))
        causal = run(world, root / "causal", "--select", "--trajectory", "causal", "--availability", world.availability,
                     "--causal", early)
        bench = run(world, root / "bench", "--select", "--trajectory", "benchmark", *stored)
        approval = decision(root / "approval.json", selection_sha256=sha256_file(causal / "selection.json"),
                            benchmark_sums_sha256=sha256_file(bench / "SHA256SUMS"))
        locked = ("--selection", causal, "--approval", approval)
        late = generate(world, root / "late", "--period", "test", *locked, "--authorization",
                        authorization(world, root / "a2.json", period="test"))
        options = ("--replay", "--trajectory", "causal", "--availability", world.availability, "--causal", late, *locked)
        replayed = run(world, root / "replayed", *options)
    return SimpleNamespace(root=root, early=early, late=late, causal=causal, bench=bench, approval=approval, locked=locked,
                           stored=stored, options=options, replayed=replayed)


# The five variants of every sensor and recipe, the outcome of claim 6b, and every file under its hash.
def test_the_causal_chain_writes_every_table(feedback_world, chain):
    names = {"issues.csv", "contributions.csv.gz", "trajectory.csv", "origin_scores.csv.gz", "weekly.csv", "feedback.csv",
             "contrasts.csv", "claim_components.csv", "scope.json"}
    listed = {line.split("  ")[1] for line in (chain.replayed / "SHA256SUMS").read_text().splitlines()}
    assert listed == names | {f"state/{s}__{r}.json" for r, sensors in cli.fr.populations().items() for s in sensors}
    table = pd.read_csv(chain.replayed / "feedback.csv")
    own = table[table["sensor"].notna() & table["descriptive"]].groupby(["recipe", "sensor"])["variant"].agg(tuple)
    assert own.tolist() == [("raw", "fixed", "online", "online-3", "window")] * 6
    claims = pd.read_csv(chain.replayed / "claim_components.csv")
    assert set(claims["claim"].astype(str)) == {"6b"} and claims["verdict"].iloc[-1] == "not confirmed"
    scope = json.loads((chain.replayed / "scope.json").read_text())
    assert len(scope["restart_checked"]) == 6
    assert scope["status"] == "exploratory" and all(s["carried"] for s in scope["starting_states"].values())
    issues = pd.read_csv(chain.replayed / "issues.csv", parse_dates=["issue"])
    assert (issues.groupby(["recipe", "sensor"]).size() == 112).all()
    last = issues[issues["issue"] >= "2026-04-25 06:00"]
    assert last["horizon_leaves_period"].all() and (last["outcome"] == "issued").all()


# Adaptive bands start the test period where validation ended, not at the fixed factor.
def test_the_test_period_starts_from_the_validation_state(feedback_world, chain):
    before, after = (pd.read_csv(folder / "trajectory.csv", parse_dates=["time"]) for folder in (chain.causal, chain.replayed))
    arm = json.loads((chain.causal / "selection.json").read_text())["recipes"]["chronos2"]["picks"]["online"]
    before, after = (f[(f["recipe"] == "chronos2") & (f["sensor"] == "BBB_STATION") & (f["arm"] == arm)] for f in (before, after))
    assert after["prior"].iloc[0] == before["factor"].iloc[-1] != 1.2 and after["resolved"].iloc[0] > 0


# Two histories of the hall, one of them blocked before the middle of the period: only the other one had a restart to
# check, and the result says so. A restart that differs stops the command.
def test_only_a_checked_restart_is_reported(feedback_world, tmp_path):
    from benchmark.snapshot import load_snapshot
    path = tmp_path / "availability.json"
    fact = {**feedback_world.fact, "start": "2026-04-05", "end": "2026-04-06", "known_at": None, "end_known_at": None}
    path.write_text(json.dumps({"snapshot_id": "sensbee-2026-04-28", "outages": [feedback_world.fact, fact]}))
    frames, parts, positions = load_snapshot(feedback_world.snapshot), {}, {}
    for recipe, file in (("chronos2", path), (feedback_world.recent, feedback_world.availability)):
        feed = cli.fr.Feed(frames, "HALL", tasks.TASKS["HALL"], recipe)
        parts["HALL", recipe] = (feed, *cli.fr.causal(feed, recipe, cli.fr.load_availability(file, "sensbee-2026-04-28")),
                                 lambda issue, inputs: (feedback_world.double([inputs.context], 96, None, 0)[0][0], "ok"))
        positions["HALL", recipe] = cli.fr.start_position({}, recipe, ["fixed", "online:0.2"], "2025")
    found = cli.replay_all(parts, "test", positions, verify_restart=True)
    assert {recipe: one.restart_checked for (_, recipe), one in found.items()} == {
        "chronos2": False, feedback_world.recent: True}
    resume = cli.fr.resume

    def lost_forecast(position):
        return cli.dataclasses.replace(position, pending=position.pending[1:])

    def lost_counts(position):  # changes no later row, only the final state
        return cli.dataclasses.replace(position, states={
            name: cli.dataclasses.replace(state, consumed={}) for name, state in position.states.items()})

    del parts["HALL", "chronos2"]
    for damage in (lost_forecast, lost_counts):
        with (patch.object(cli.fr, "resume", autospec=True, side_effect=lambda *a: damage(resume(*a))),
              pytest.raises(ValueError, match="A RESTART AT")):
            cli.replay_all(parts, "test", positions, verify_restart=True)


# The same inputs in another order, in another folder: the same bytes in every listed file.
def test_a_repeat_gives_the_same_files(feedback_world, chain, tmp_path):
    again = run(feedback_world, tmp_path / "again", *chain.options)
    assert (again / "SHA256SUMS").read_text() == (chain.replayed / "SHA256SUMS").read_text()
    sources = json.loads(feedback_world.sources.read_text())
    sources["runs"].reverse()
    (tmp_path / "reversed.json").write_text(json.dumps(sources))
    bench = run(feedback_world, tmp_path / "bench", "--select", "--trajectory", "benchmark", "--sources",
                tmp_path / "reversed.json", "--results", feedback_world.results)
    assert (bench / "SHA256SUMS").read_text() == (chain.bench / "SHA256SUMS").read_text()


# The benchmark history: its selection is a diagnostic, its replay uses the causal picks with its own states, and it
# judges claim 6 only.
def test_the_benchmark_history_stays_apart(feedback_world, chain, tmp_path):
    options = ("--replay", "--trajectory", "benchmark", *chain.stored, *chain.locked)
    out = run(feedback_world, tmp_path / "out", *options, "--states", chain.bench)
    assert json.loads((chain.bench / "selection.json").read_text())["role"].startswith("diagnostic")
    assert set(pd.read_csv(out / "claim_components.csv")["claim"].astype(str)) == {"6"}
    state = json.loads((out / "state/HALL__chronos2.json").read_text())["position"]["identity"]
    assert state["trajectory"] == "benchmark" and state["continues"] == sha256_file(chain.bench / "state/HALL__chronos2.json")
    issues = pd.read_csv(out / "issues.csv")
    assert set(issues["reason"]) == {"ok", "excluded", "target_gap", "recent_gap", "no_full_horizon"}
    with pytest.raises(ValueError, match="NOT THE NEEDED select FOLDER"):  # the causal states
        run(feedback_world, tmp_path / "no", *options, "--states", chain.causal)
    wrong = decision(tmp_path / "wrong.json", selection_sha256=sha256_file(chain.causal / "selection.json"),
                     benchmark_sums_sha256=None)
    with pytest.raises(ValueError, match="OTHER BENCHMARK STATES"):
        run(feedback_world, tmp_path / "no", "--replay", "--trajectory", "benchmark", *chain.stored, "--selection",
            chain.causal, "--approval", wrong, "--states", chain.bench)
    diagnostic = decision(tmp_path / "d.json", selection_sha256=sha256_file(chain.bench / "selection.json"),
                          benchmark_sums_sha256=None)
    with pytest.raises(ValueError, match="NOT THE NEEDED select FOLDER.*trajectory"):  # reject before reading states
        run(feedback_world, tmp_path / "no", *chain.options[:7], "--selection", chain.bench, "--approval", diagnostic)
    assert not (tmp_path / "no").exists()


# Both histories of every scheduled time, and the parity with the stored widened run.
def test_the_inventory_names_every_time_and_what_is_missing(feedback_world, chain, tmp_path):
    out = run(feedback_world, tmp_path / "out", "--inventory", *chain.stored, "--availability", feedback_world.availability)
    table = pd.read_csv(out / "inventory.csv", keep_default_na=False, parse_dates=["issue"])
    assert len(table) == 6 * 2 * 112 and not table.duplicated(["recipe", "sensor", "issue"]).any()
    own = table[(table["recipe"] == "chronos2") & (table["sensor"] == "AAA_STATION")].set_index("issue")
    gap = own.loc["2026-03-12"]
    assert gap["benchmark"].tolist() == ["target_gap", *["recent_gap"] * 3] and gap["causal"].tolist() == ["ok", *["recent_gap"] * 3]
    assert gap["causal_source"].tolist() == ["missing", "", "", ""]
    assert (own.loc["2026-04-25 06:00":"2026-04-25 18:00", "causal_source"] == "missing").all()
    assert pd.read_csv(out / "parity.csv")["largest_difference"].max() < 1e-6


# The history table takes its gammas from the locked selection.
def test_the_history_table_uses_the_locked_gammas(feedback_world, chain, tmp_path):
    out = run(feedback_world, tmp_path / "out", "--by-history", *chain.stored, *chain.locked)
    table = pd.read_csv(out / "by_history.csv")
    picks = json.loads((chain.causal / "selection.json").read_text())["recipes"]
    for recipe, source in report.HISTORY_RECIPES.items():
        gamma = float(picks[source]["picks"]["online"].split(":")[1])
        assert (table.loc[table["recipe"] == recipe, "gamma"] == gamma).all()
    assert table["available"].all() and len(table) == 21


# --- What must not run

# A selection on forecasts of the test period, a replay of the validation period, and stored runs of the wrong period.
def test_each_mode_takes_only_its_own_period(feedback_world, chain, tmp_path):
    base = ("--trajectory", "causal", "--availability", feedback_world.availability, "--causal")
    with pytest.raises(ValueError, match="period"):
        run(feedback_world, tmp_path / "no", "--select", *base, chain.late)
    with pytest.raises(ValueError, match="period"):
        run(feedback_world, tmp_path / "no", "--replay", *base, chain.early, *chain.locked)
    sources = json.loads(feedback_world.sources.read_text())
    for entry in sources["runs"]:
        entry["period"] = {"validation": "test", "test": "validation"}[entry["period"]]
    (tmp_path / "swapped.json").write_text(json.dumps(sources))
    with pytest.raises(ValueError, match="ON validation"):
        run(feedback_world, tmp_path / "no", "--select", "--trajectory", "benchmark", "--sources", tmp_path / "swapped.json",
            "--results", feedback_world.results)
    assert not (tmp_path / "no").exists()


# A missing eligible forecast stops the replay. It neither runs a model nor skips the issue.
def test_a_replay_never_fills_a_missing_forecast(feedback_world, chain, tmp_path):
    folder = shutil.copytree(chain.late, tmp_path / "late")
    ledger = pd.read_csv(folder / "issues.csv", keep_default_na=False)
    ledger.loc[(ledger["status"] == "ok").idxmax(), ["status", "reason"]] = ["skipped", "recent_gap"]
    ledger.to_csv(folder / "issues.csv", index=False)
    options = [folder if o == chain.late else o for o in chain.options]
    with pytest.raises(ValueError, match="HASH MISMATCH"):
        run(feedback_world, tmp_path / "no", *options)
    lines = [line for line in (folder / "SHA256SUMS").read_text().splitlines() if "issues.csv" not in line]
    (folder / "SHA256SUMS").write_text("\n".join([f"{sha256_file(folder / 'issues.csv')}  issues.csv", *lines]) + "\n")
    with doubles(feedback_world) as build, pytest.raises(ValueError, match="DO NOT MATCH THE ISSUE LEDGER"):
        run(feedback_world, tmp_path / "no", *options)
    build.assert_not_called()


# Another period, commit, path or snapshot, too few calls, no name, uncommitted code or online access: no model is loaded.
@pytest.mark.parametrize("change, message", [
    ({"period": "test"}, "NOT AUTHORIZED"), ({"commit": "c" * 40}, "NOT AUTHORIZED"),
    ({"numerical_path": "batched"}, "NOT AUTHORIZED"), ({"availability_sha256": "0" * 64}, "NOT AUTHORIZED"),
    ({"max_issues": 100}, "FORECASTS NEEDED, 100 AUTHORIZED"), ({"approved_by": " "}, "NAMES NOBODY"),
    ({"extra": 1}, "NEEDS EXACTLY"), ({"dirty": True}, "uncommitted"), ({"offline": "0"}, "HF_HUB_OFFLINE")])
def test_generation_needs_a_fitting_authorization(feedback_world, tmp_path, change, message):
    code = {**CLEAN, "dirty": change.pop("dirty", False)}
    offline = change.pop("offline", "1")
    path = authorization(feedback_world, tmp_path / "a.json", **change)
    with (doubles(feedback_world) as build, patch.object(cli, "git_state", autospec=True, return_value=code),
          patch.dict(os.environ, {"HF_HUB_OFFLINE": offline}), pytest.raises(ValueError, match=message)):
        run(feedback_world, tmp_path / "no", "--generate-causal", "--period", "validation", "--availability",
            feedback_world.availability, "--authorization", path)
    build.assert_not_called()


# A timing run stops after 2 issues per sensor and recipe, is counted before the limit applies, and can't be replayed.
def test_a_timing_run_is_partial_and_unusable(feedback_world, tmp_path):
    out = generate(feedback_world, tmp_path / "timing", "--period", "validation", "--limit", 2, "--authorization",
                   authorization(feedback_world, tmp_path / "a.json", max_issues=12))
    record = json.loads((out / "run.json").read_text())
    assert record["forecasts"] == 12 and len(record["seconds"]) == 7
    with pytest.raises(ValueError, match="partial"):
        run(feedback_world, tmp_path / "no", "--select", "--trajectory", "causal", "--availability",
            feedback_world.availability, "--causal", out)


# An approval of another selection, and a checkpoint moved to another sensor, are refused.
def test_the_locked_settings_and_states_must_be_the_approved_ones(feedback_world, chain, tmp_path):
    other = decision(tmp_path / "other.json", selection_sha256="0" * 64, benchmark_sums_sha256=None)
    with pytest.raises(ValueError, match="ANOTHER SELECTION"):
        run(feedback_world, tmp_path / "no", *chain.options[:-1], other)
    folder = shutil.copytree(chain.causal, tmp_path / "causal")
    shutil.copy(folder / "state/AAA_STATION__chronos2.json", folder / "state/BBB_STATION__chronos2.json")
    options = [folder if o == chain.causal else o for o in chain.options]
    with pytest.raises(ValueError, match="HASH MISMATCH"):
        run(feedback_world, tmp_path / "no", *options)
    sums = {line.split("  ")[1]: line for line in (folder / "SHA256SUMS").read_text().splitlines()}
    name = "state/BBB_STATION__chronos2.json"
    sums[name] = f"{sha256_file(folder / name)}  {name}"
    (folder / "SHA256SUMS").write_text("\n".join(sums.values()) + "\n")
    with pytest.raises(ValueError, match="ANOTHER REPLAY"):
        run(feedback_world, tmp_path / "no", *options)


# An existing folder, the repository and the inputs are never written to.
def test_no_existing_or_protected_folder_is_written(feedback_world, chain, tmp_path):
    options = ("--inventory", *chain.stored, "--availability", feedback_world.availability)
    before = sha256_file(chain.replayed / "SHA256SUMS")
    with pytest.raises(FileExistsError):
        run(feedback_world, chain.replayed, *options)
    for place in (PROJECT_ROOT / "new", feedback_world.snapshot / "new", feedback_world.results / "new"):
        with pytest.raises(ValueError, match="PROTECTED"):
            run(feedback_world, place, *options)
        assert not place.exists()
    assert sha256_file(chain.replayed / "SHA256SUMS") == before


# Missing options, options of another mode or history, and a limit outside generation end with a usage error.
@pytest.mark.parametrize("options", [
    "--select", "--select --trajectory causal --availability a", "--select --trajectory causal --availability a --causal c --sources s",
    "--select --trajectory benchmark --sources s --results r --period test",
    "--replay --trajectory causal --availability a --causal c", "--generate-causal --period test --availability a --authorization z",
    "--replay --trajectory benchmark --sources s --results r --selection x --approval y",
    "--inventory --sources s --results r --availability a --limit 3", "--inventory --select",
    "--generate-causal --period validation --availability a --authorization z --limit 0", "--by-history --sources s --results r"])
def test_wrong_options_stop_before_any_work(options, tmp_path):
    with patch.object(cli, "load_snapshot", autospec=True) as load, pytest.raises(SystemExit) as stop:
        cli.main([*options.split(), "--snapshot", "s", "--out", str(tmp_path / "no")])
    assert stop.value.code == 2
    load.assert_not_called()


# The service can import the feedback functions without a model library, the service app, or any file written.
def test_the_feedback_module_imports_without_side_effects(tmp_path):
    code = ("import sys, os; before = set(os.listdir('.')); import benchmark.feedback; "
            "heavy = {'torch', 'chronos', 'transformers', 'fastapi', 'sqlite3', 'huggingface_hub', 'src.service'} & set(sys.modules); "
            "print(sorted(heavy), sorted(set(os.listdir('.')) - before))")
    found = subprocess.run([sys.executable, "-B", "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)})
    assert found.stdout.strip() == "[] []"


# A nullable authorizer is a missing name, even on a correctly formatted decision.
def test_null_approver_is_refused(tmp_path):
    path = decision(tmp_path / "approval.json", approved_by=None)
    with pytest.raises(ValueError, match="NAMES NOBODY"):
        cli.read_decision(path, set())


# Recompute the local checksums after substituting another state of the very same sensor and recipe.
def test_same_identity_checkpoint_needs_the_approved_digest(feedback_world, chain, tmp_path):
    folder = shutil.copytree(chain.causal, tmp_path / "causal")
    path = folder / "state/AAA_STATION__chronos2.json"
    old = sha256_file(path)
    pos = cli.fr.resume(path, {})
    arm = json.loads((folder / "selection.json").read_text())["recipes"]["chronos2"]["picks"]["online"]
    pos.states[arm] = cli.dataclasses.replace(pos.states[arm], factors=(2.7,))
    cli.fr.checkpoint(path, pos)
    sums = folder / "SHA256SUMS"
    sums.write_text(sums.read_text().replace(old, sha256_file(path)))
    with pytest.raises(ValueError, match="APPROVED STATE"):
        run(feedback_world, tmp_path / "no", *(folder if o == chain.causal else o for o in chain.options))


# Valid hashes on a different numerical path, without a matching receipt or with another issue ledger must not make it
# a causal source.
@pytest.mark.parametrize("damage", ["numerical_path", "seed", "model", "weights", "receipt", "skipped", "extra",
                                    "budget", "count", "dirty", "authorization", "commit", "reason", "unscheduled"])
def test_generated_input_identity_is_checked(feedback_world, chain, tmp_path, damage):
    folder = shutil.copytree(chain.early, tmp_path / "early")
    scope = json.loads((folder / "scope.json").read_text())
    if damage == "receipt":
        (folder / "run.json").unlink()
    elif damage in ("budget", "count", "dirty", "authorization", "commit"):
        receipt = json.loads((folder / "run.json").read_text())
        if damage == "budget":  # approved for fewer calls than were made
            scope["authorization"]["max_issues"] = receipt["authorization"]["max_issues"] = 1
        elif damage == "count":
            receipt["forecasts"] -= 1
        elif damage == "authorization":
            receipt["authorization"]["approved_by"] = "someone else"
        else:
            receipt["code"].update({"dirty": True} if damage == "dirty" else {"commit": "d" * 40})
        (folder / "run.json").write_text(json.dumps(receipt))
    elif damage in ("reason", "unscheduled"):
        ledger = pd.read_csv(folder / "issues.csv", keep_default_na=False)
        row = ledger[ledger["status"] == "skipped"].index[0]
        if damage == "reason":
            ledger.loc[row, "reason"] = "hall_closed"
        else:
            ledger = pd.concat([ledger, ledger.loc[[row]].assign(issue="2026-05-01T00:00:00.000000")])
        ledger.to_csv(folder / "issues.csv", index=False)
    elif damage == "extra":
        ledger = pd.read_csv(folder / "issues.csv", keep_default_na=False)
        row = ledger[ledger["status"] == "skipped"].index[0]
        s, r, issue = ledger.loc[row, ["sensor", "recipe", "issue"]]
        ledger.loc[row, ["status", "reason"]] = ["ok", ""]
        ledger.to_csv(folder / "issues.csv", index=False)
        raw = cli.fr.read_causal(chain.early / "issues.csv", chain.early / "forecasts.csv.gz").raw
        raw[s, r, pd.Timestamp(issue)] = np.ones((96, 9))
        cli.fr.forecast_table(raw).to_csv(folder / "forecasts.csv.gz", index=False)
        receipt = json.loads((folder / "run.json").read_text())
        receipt["forecasts"] += 1
        (folder / "run.json").write_text(json.dumps(receipt))
    elif damage == "skipped":
        ledger = pd.read_csv(folder / "issues.csv", keep_default_na=False)
        row = ledger[ledger["status"] == "skipped"].index[0]
        ledger.drop(row).to_csv(folder / "issues.csv", index=False)
    elif damage in ("model", "weights"):
        if damage == "model":
            scope["model"]["params"]["model_id"] = "other"
        else:
            scope["model"]["weights_sha256"] = "1" * 64
    else:
        scope[damage] = "batched" if damage == "numerical_path" else 99
    (folder / "scope.json").write_text(json.dumps(scope))
    sums = folder / "SHA256SUMS"
    names = [line.split("  ")[1] for line in sums.read_text().splitlines()]
    sums.write_text("".join(f"{sha256_file(folder / n)}  {n}\n" for n in names))
    args = SimpleNamespace(trajectory="causal", causal=folder, availability=feedback_world.availability)
    with pytest.raises(ValueError, match="GENERATED|FORECAST|RECEIPT|LEDGER|differ"):
        cli.history_source(args, "validation", cli.fr.snapshot_identity(feedback_world.snapshot),
                           cli.load_snapshot(feedback_world.snapshot))


# No run may escape its results root, even if a symlink points at a genuine matching run.
@pytest.mark.parametrize("route", ["relative", "absolute", "symlink"])
def test_source_paths_stay_under_results(feedback_world, tmp_path, route):
    root = tmp_path / "results"
    root.mkdir()
    entry = json.loads(feedback_world.sources.read_text())["runs"][0]
    valid = feedback_world.results / entry["run"]
    if route == "symlink":
        (root / valid.name).symlink_to(valid, target_is_directory=True)
    else:
        entry["run"] = str(valid) if route == "absolute" else os.path.relpath(valid, root)
    path = tmp_path / "inputs.json"
    path.write_text(json.dumps({"runs": [entry]}))
    args = SimpleNamespace(results=root, sources=path, snapshot=feedback_world.snapshot)
    with pytest.raises(ValueError, match="SOURCE PATH"):
        cli.read_sources(args, {("chronos2", "validation")}, cli.load_snapshot(feedback_world.snapshot))


# Every fixed recipe must be present once, independently of its numerical agreement.
def test_inventory_needs_every_fixed_recipe(feedback_world, tmp_path):
    data = json.loads(feedback_world.sources.read_text())
    data["fixed"] = [data["fixed"][0]] * 3
    path = tmp_path / "inputs.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="FIXED REFERENCES"):
        run(feedback_world, tmp_path / "no", "--inventory", "--sources", path, "--results", feedback_world.results,
            "--availability", feedback_world.availability)


# An additional accepted outage affects retrospective truth, including origins issued before detection.
def test_availability_excludes_extra_outages_from_truth(feedback_world, tmp_path):
    known = {**feedback_world.fact, "start": "2026-03-09 00:00", "end": "2026-03-10 00:00",
             "known_at": "2026-03-09 19:00", "end_known_at": "2026-03-10 00:00"}
    path = tmp_path / "availability.json"
    path.write_text(json.dumps({"snapshot_id": "sensbee-2026-04-28", "outages": [known, feedback_world.fact]}))
    data = cli.load_snapshot(feedback_world.snapshot)
    assert not data["HALL"]["created_at"].between(known["start"], known["end"], inclusive="left").any()
    world = SimpleNamespace(**{**vars(feedback_world), "availability": path})
    folder = generate(world, tmp_path / "early", "--period", "validation", "--authorization",
                      authorization(world, tmp_path / "decision.json"))
    args = SimpleNamespace(trajectory="causal", causal=folder, availability=path)
    parts, _ = cli.history_source(args, "validation", cli.fr.snapshot_identity(world.snapshot), data)
    feed, decide, *_ = parts["HALL", "chronos2"]
    assert decide(pd.Timestamp(known["start"])).reason == "ok"
    truth = feed.truth(pd.Timestamp(known["end"]))
    assert truth.loc[known["start"]:].isna().all()


# The completion timestamp exists for every forecast step. Arrival is unknown until an observation exists.
def test_available_time_requires_an_outcome(chain):
    rows = pd.read_csv(chain.replayed / "contributions.csv.gz", usecols=["reason", "available_at"])
    missing = rows["reason"].isin(["no_outcome", "pending", "unavailable"])
    assert missing.any() and rows.loc[missing, "available_at"].isna().all()
    assert rows.loc[~missing, "available_at"].notna().all()
