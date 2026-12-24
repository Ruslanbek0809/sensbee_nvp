# The January path end to end on a made-up snapshot: the runner, the outage file and every report command that the
# confirmatory run needs. Synthetic numbers, no weights, no real data after 2026-10-01.
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from benchmark import runner, tasks
from benchmark.models import CHRONOS2
from benchmark.snapshot import sha256_file, write_raw_csv
from scripts import make_report, run_harness

pytest.importorskip("statsmodels")
COMMIT = "a" * 40
CHRONOS = dict(model_id=CHRONOS2[0], revision=CHRONOS2[1], point_only=False, cross_learning=False,
               library="chronos-forecasting", dtype="float32", device="cpu", context_length=8192, batch_size=256,
               torch_threads=5)


# Six stations with data from 2026-11-10 on, so origins become valid on 2026-12-08. Both snapshots end on 2027-01-04.
@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> dict:
    root = tmp_path_factory.mktemp("january")
    times = pd.date_range("2026-11-10", "2027-01-04", freq="15min", inclusive="left")
    rng, world = np.random.default_rng(0), {"root": root, "runs": {}}
    for prefix, net in (("sensbee", "january"), ("external", "external_january")):
        folder, sensors = root / f"{prefix}-2027-01-04", {}
        for i, name in enumerate(tasks.set_stations(net)):
            wave = 5 * np.sin(2 * np.pi * np.arange(len(times)) / 96) + np.cumsum(rng.normal(size=len(times))) / 20 + i
            file = f"raw/{name}.csv.gz"
            raw = pd.DataFrame({"created_at": times, "temperature": wave})
            sensors[name] = {"file": file, "sha256": write_raw_csv(raw, folder / file)}
        (folder / "manifest.json").write_text(json.dumps(
            {"snapshot_id": folder.name, "until": "2027-01-04T00:00:00", "sensors": sensors}))
        outages = root / f"{net}.json"
        first = tasks.set_stations(net)[0]
        outages.write_text(json.dumps({"snapshot_id": folder.name, "outages": [
            {"sensors": [first], "start": "2026-12-20 00:00", "end": "2026-12-20 12:00", "reason": "test",
             "evidence": "made up"}]}))
        world[net] = folder, outages

    # January halls need their own history. These two snapshots hold stations only.
    def stations_only(frames: dict, until: pd.Timestamp) -> tuple:
        halls = {name: task for name, task in tasks.TASKS.items() if task.kind == "regular"}
        with patch.object(tasks, "TASKS", halls):
            return ORIGINAL(frames, until)
    world["patch"] = stations_only

    # Neighbour recipes lie closer to the truth than the others, by a fixed shift of yesterday's values.
    def forecaster(shift: float):
        def forecast(batch: list, horizon: int, levels: tuple, seed: int, covariates: list | None = None) -> tuple:
            quantiles, status = runner.seasonal_naive_forecaster(96)(batch, horizon, levels, seed)
            noise = np.array([np.sin(c.index[-1].dayofyear) for c in batch])[:, None, None]
            return quantiles + shift + noise * shift / 2, status
        return forecast

    with (patch.object(tasks, "january_tasks", stations_only),
          patch.object(runner, "git_state", autospec=True,
                       return_value=dict(repo="sensbee_nvp", dirty=False, commit=COMMIT))):
        for net in ("january", "external_january"):
            snapshot, outages = world[net]
            roster, _ = tasks.task_set(net, snapshot, outages)
            made = world["runs"][net] = []
            for cov, shift in ((None, 3.), ("sun", 2.), ("stations", 1.)):
                name = "chronos2" + (f"+{cov}" if cov else "")
                made.append(runner.run(forecaster(shift), name, snapshot, root / "runs", tasks=roster,
                                       context_days=(1, 28), model_params=CHRONOS, covariates=cov, task_set=net,
                                       model_info={"chronos-forecasting": "2.3.2"}, outages=outages,
                                       run_id=f"{net}_{name}"))
    return world


ORIGINAL = tasks.january_tasks


# The release inventory: the identity of both snapshots and the hash of every run file.
def inventory(world: dict, runs: list[Path], path: Path) -> Path:
    path.write_text(json.dumps({
        "commit": COMMIT, "runs": {r.name: {f.name: sha256_file(f) for f in r.iterdir()} for r in runs},
        "snapshots": {net: [world[net][0].name, sha256_file(world[net][0] / "manifest.json")]
                      for net in ("january", "external_january")}}))
    return path


# Call a command line the way the runbook does and return the new report folder.
def report(world: dict, monkeypatch: pytest.MonkeyPatch, out: Path, *arguments: object) -> Path:
    monkeypatch.setattr(tasks, "january_tasks", world["patch"])
    monkeypatch.setattr(sys, "argv", ["make_report.py", "--out", str(out), *map(str, arguments)])
    make_report.main()
    folder, = out.iterdir()
    return folder


@pytest.mark.parametrize("net", ["january", "external_january"])
def test_january_solar_control_from_runs_to_verdict(world, monkeypatch, tmp_path, net):
    snapshot, outages = world[net]
    runs = world["runs"][net][1:]
    lock = inventory(world, runs, tmp_path / "lock.json")
    folder = report(world, monkeypatch, tmp_path / "out", "--task-set", net, "--snapshot", snapshot, "--outages",
                    outages, "--neighbours", "solar", "--padded-lock", lock, "--runs", *runs)
    table = pd.read_csv(folder / "families.csv")
    assert len(table) == 6 and table.family.eq("F6-S").all() and table.snapshot_id.eq(snapshot.name).all()
    assert table.verdict.eq("robust favorable").all() and (table.gain > 0).all()
    first = table.sensor == tasks.set_stations(net)[0]
    assert (table.n_origins[first] < table.n_origins[~first].min()).all()  # its outage costs origins
    meta = json.loads((folder / "report.json").read_text())
    assert meta["outages"] == {net: sha256_file(outages)} and meta["snapshots"][net][0] == snapshot.name
    assert "January" in (folder / "summary.md").read_text()

    # A file changed after the inventory was made, or another outage list, must stop the report.
    changed = json.loads(lock.read_text())
    changed["runs"][runs[0].name]["metrics.csv"] = "0" * 64
    lock.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="LOCK"):
        report(world, monkeypatch, tmp_path / "a", "--task-set", net, "--snapshot", snapshot, "--outages", outages,
               "--neighbours", "solar", "--padded-lock", lock, "--runs", *runs)
    empty = tmp_path / "none.json"
    empty.write_text(json.dumps({"snapshot_id": snapshot.name, "outages": []}))
    with pytest.raises(ValueError, match="TASK MISMATCH"):
        report(world, monkeypatch, tmp_path / "b", "--task-set", net, "--snapshot", snapshot, "--outages", empty,
               "--neighbours", "solar", "--padded-lock", inventory(world, runs, lock), "--runs", *runs)


# A single padded pair per network. The gate covers both January networks and stays closed on incomplete evidence.
def test_january_padded_mode_needs_both_networks(world, monkeypatch, tmp_path):
    runs = [r for net in ("january", "external_january") for r in world["runs"][net][:1]]
    with patch.object(runner, "git_state", autospec=True,
                      return_value=dict(repo="sensbee_nvp", dirty=False, commit=COMMIT)):
        for net in ("january", "external_january"):
            snapshot, outages = world[net]
            monkeypatch.setattr(tasks, "january_tasks", world["patch"])
            roster, _ = tasks.task_set(net, snapshot, outages)
            for cov in ("sun", "stations"):
                name, mask = runner.short_target_recipe(1, (28,), roster, net, cov)
                runs.append(runner.run(lambda batch, h, levels, seed, covariates: runner.naive_forecaster(
                    batch, h, levels, seed), name, snapshot, tmp_path / "runs", tasks=roster, context_days=(28,),
                    model_params=CHRONOS | mask, model_info={"chronos-forecasting": "2.3.2"}, covariates=cov,
                    task_set=net, target_days=1, outages=outages, run_id=f"{net}_{name}"))
    lock = inventory(world, runs, tmp_path / "lock.json")
    folder = report(world, monkeypatch, tmp_path / "out", "--task-set", "january", "--snapshot", world["january"][0],
                    "--outages", world["january"][1], "--peer-snapshot", world["external_january"][0],
                    "--peer-outages", world["external_january"][1], "--neighbours", "padded", "--padded-lock", lock,
                    "--runs", *runs)
    table, gate = pd.read_csv(folder / "families.csv"), pd.read_csv(folder / "gate_p.csv")
    assert len(gate) == 48 and gate.overall.eq("incomplete").all()
    assert set(gate.snapshot_id) == {"sensbee-2027-01-04", "external-2027-01-04"}
    assert table.groupby("population").size().to_dict() == {"DWD": 6, "SensBee": 6}
    assert table.loc[table.context == "7d", "verdict"].eq("incomplete").all()


# A network without any run is reported as incomplete, as in October. It must not stop the report.
def test_january_padded_mode_reports_a_network_without_runs(world, monkeypatch, tmp_path):
    runs = world["runs"]["january"][:1]
    folder = report(world, monkeypatch, tmp_path / "out", "--task-set", "january", "--snapshot", world["january"][0],
                    "--outages", world["january"][1], "--peer-snapshot", world["external_january"][0],
                    "--peer-outages", world["external_january"][1], "--neighbours", "padded", "--padded-lock",
                    inventory(world, runs, tmp_path / "lock.json"), "--runs", *runs)
    table = pd.read_csv(folder / "families.csv")
    assert table.groupby("population").size().to_dict() == {"DWD": 6, "SensBee": 6}
    assert table.verdict.eq("incomplete").all()


# The main January report keeps every planned position, also those without a run, in the Holm correction.
def test_january_report_keeps_absent_models_in_the_family(world, monkeypatch, tmp_path):
    from benchmark.report import holm
    snapshot, outages = world["january"]
    monkeypatch.setattr(tasks, "january_tasks", world["patch"])
    roster, _ = tasks.task_set("january", snapshot, outages)
    point = dict(library="autogluon.timeseries", model="SeasonalNaive", point_only=False)
    reference = runner.run(runner.seasonal_naive_forecaster(96), "ag_snaive96", snapshot, tmp_path / "runs",
                           tasks=roster, context_days=(28,), model_params=point, task_set="january", outages=outages)
    runs = [reference, *world["runs"]["january"]]
    folder = report(world, monkeypatch, tmp_path / "out", "--task-set", "january", "--snapshot", snapshot,
                    "--outages", outages, "--runs", *runs)
    table, plan = pd.read_csv(folder / "families.csv"), pd.read_csv(folder / "family_manifest.csv")
    pd.testing.assert_frame_equal(table[plan.columns], plan)
    first = table[table.family == "F1"]
    assert len(first) == 18 and first.pvalue_ewc.notna().sum() == 3
    assert first.verdict.value_counts().to_dict() == {"incomplete": 15, "robust contrary": 3}
    assert first.pvalue_holm_ewc.dropna().tolist() == pytest.approx(holm(first.pvalue_ewc)[0].dropna().tolist())
    assert first.pvalue_holm_ewc.min() == pytest.approx(18 * first.pvalue_ewc.min())
    meta = json.loads((folder / "report.json").read_text())["plan"]
    assert meta["planned"] == len(plan) and meta["computed"] == int((table.verdict != "incomplete").sum())
    for wrong in (["--test", "F9", "chronos2@28d", "ag_snaive96@28d"], ["--common-origins"]):
        with pytest.raises(SystemExit):
            report(world, monkeypatch, tmp_path / "bad", "--task-set", "january", "--snapshot", snapshot, "--outages",
                   outages, "--runs", *runs, *wrong)


# No January run without an outage file. The run names the file it used and leaves out the excluded origins.
def test_january_run_requires_and_records_the_outage_file(world, monkeypatch, tmp_path, capsys):
    snapshot, outages = world["external_january"]
    command = ["run_harness.py", "--snapshot", str(snapshot), "--task-set", "external_january", "--out",
               str(tmp_path / "runs"), "--model", "naive", "--contexts", "28", "--sensors", "DWD_MARTINRODA"]
    monkeypatch.setattr(sys, "argv", command)
    with pytest.raises(SystemExit):
        run_harness.main()
    assert "--outages" in capsys.readouterr().err and not (tmp_path / "runs").exists()
    monkeypatch.setattr(sys, "argv", [*command, "--outages", str(outages)])
    run_harness.main()
    folder, = (tmp_path / "runs").iterdir()
    record = json.loads((folder / "run.json").read_text())
    assert record["outages"] == {"file": outages.name, "sha256": sha256_file(outages)}
    assert record["counts"]["DWD_MARTINRODA"]["reasons"]["excluded"] == 9


# Changing only evidence keeps every exclusion identical but changes the approved input.
@pytest.mark.parametrize("mode", ["solar", "onboarding"])
def test_outage_evidence_is_bound_to_each_run(world, tmp_path, monkeypatch, mode):
    from benchmark import onboarding_inputs
    net = "external_january"
    snapshot, outages = world[net]
    runs = world["runs"][net][1:]
    changed = tmp_path / "changed.json"
    changed.write_text(outages.read_text().replace("made up", "withdrawn"))
    with pytest.raises(ValueError, match="OUTAGE"):
        if mode == "solar":
            lock = inventory(world, runs, tmp_path / "lock.json")
            report(world, monkeypatch, tmp_path / "out", "--task-set", net, "--snapshot", snapshot,
                   "--outages", changed, "--neighbours", "solar", "--padded-lock", lock, "--runs", *runs)
        else:
            onboarding_inputs.load_inputs(runs, snapshot, net, changed)


# Refuse direct calls with missing input or an incorrect calendar, even before a forecaster is called.
@pytest.mark.parametrize("case", ["missing", "stale", "replaced"])
def test_runner_binds_outages_before_forecasting(world, tmp_path, case):
    net = "external_january"
    snapshot, original = world[net]
    path = tmp_path / "input.json"
    path.write_bytes(original.read_bytes())
    roster, _ = tasks.task_set(net, snapshot, path)
    digest = sha256_file(path)
    empty = json.dumps({"snapshot_id": snapshot.name, "outages": []})

    def replace_file(*args):
        path.write_text(empty)
        return runner.naive_forecaster(*args)

    if case == "stale":
        path.write_text(empty)
    kwargs = dict(tasks=roster, context_days=(28,), task_set=net, outages=None if case == "missing" else path)
    if case != "replaced":
        with pytest.raises(ValueError, match="OUTAGE"):
            runner.run(replace_file, "naive", snapshot, tmp_path / "runs", **kwargs)
        assert not (tmp_path / "runs").exists()
    else:
        folder = runner.run(replace_file, "naive", snapshot, tmp_path / "runs", **kwargs)
        assert sha256_file(path) != digest
        assert json.loads((folder / "run.json").read_text())["outages"]["sha256"] == digest


# Without a single complete contrast the report must still account for every position.
def test_reference_only_preserves_the_plan(world, tmp_path, monkeypatch):
    snapshot, outages = world["january"]
    monkeypatch.setattr(tasks, "january_tasks", world["patch"])
    roster, _ = tasks.task_set("january", snapshot, outages)
    ref = runner.run(runner.seasonal_naive_forecaster(96), "ag_snaive96", snapshot, tmp_path / "runs",
                     tasks=roster, context_days=(28,), task_set="january", outages=outages)
    folder = report(world, monkeypatch, tmp_path / "out", "--task-set", "january", "--snapshot", snapshot,
                    "--outages", outages, "--runs", ref)
    table = pd.read_csv(folder / "families.csv")
    meta = json.loads((folder / "report.json").read_text())["plan"]
    assert meta["computed"] == 0 and meta["unavailable"] == len(table) == meta["planned"] > 0
    assert table.verdict.eq("incomplete").all() and table.pvalue_holm_ewc.isna().all()


# Exercise the real merge and family correction with identical grids and different seed coverage.
@pytest.mark.parametrize("model, family", [("chronos2_ft_tuned", "F7"), ("ag_patchtst_tuned", "F3")])
def test_january_seed_completeness(world, tmp_path, model, family):
    from benchmark.report import family_tests, january_plan, load_runs
    plain = world["runs"]["january"][0]
    source = json.loads((plain / "run.json").read_text())
    metrics = pd.read_csv(plain / "metrics.csv")
    metrics["MAE"] *= .5
    aliases = {}
    for seed in range(6):
        path = tmp_path / str(seed)
        path.mkdir()
        (path / "run.json").write_text(json.dumps(dict(source, model=model + "_config", seed=seed, run_id=path.name)))
        metrics.to_csv(path / "metrics.csv", index=False)
        aliases[str(path)] = model
    roster = {s: tasks.TASKS[s] for s in source["counts"]}
    tests, plan = january_plan(roster, source["snapshot"]["id"])
    tests = [t for t in tests if t.family == family and model in (t.model, t.against)]
    for count in (1, 4, 5):
        records, rows = load_runs([plain, *map(Path, list(aliases)[:count])], aliases)
        table = family_tests(rows, records, tests, plan)
        affected = table[(table.model == model) | (table.against == model)]
        assert len(affected) == len(roster)
        if count < 5:
            assert affected.verdict.eq("incomplete").all() and affected.pvalue_ewc.isna().all()
            assert affected.note.str.contains("seed", case=False).all()
        else:
            assert affected.pvalue_ewc.notna().all()
    with pytest.raises(ValueError, match="SEED"):
        load_runs(list(map(Path, aliases)), aliases)
