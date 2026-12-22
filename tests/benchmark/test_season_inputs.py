# Synthetic saved rows only. No model or private snapshot is required.
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from benchmark import season_inputs as src, tasks as t
from benchmark.metrics import window_metrics
from benchmark.snapshot import sha256_file, write_raw_csv, TIME_FORMAT


# One valid day per synthetic network. The linear target gives yesterday an error and scale of 96.
def sources(tmp_path, monkeypatch):
    paths, runs = [], []
    for i, (net, attr) in enumerate([("october", "TASKS"), ("external", "EXTERNAL_TASKS")]):
        s = f"W{i}"
        old = t.SensorTask("temperature", "AVG", "regular", "2025-11-30", "2025-12-01")
        monkeypatch.setattr(t, attr, {s: old})
        task = t.seasonal_tasks(net)[s]
        path = tmp_path / net
        paths.append(path)
        idx = pd.date_range("2025-10-04", periods=29*96, freq="15min")
        raw = pd.DataFrame(dict(created_at=idx, temperature=np.arange(len(idx), dtype=float)))
        h = write_raw_csv(raw, path / "raw.csv.gz")
        manifest = path / "manifest.json"
        manifest.write_text(json.dumps(dict(snapshot_id=net, sensors={s: dict(file="raw.csv.gz", sha256=h)})))
        digest = sha256_file(manifest)
        monkeypatch.setitem(t.SEASON_NETWORKS, digest, net)
        model = "ag_snaive96"
        folder = tmp_path / f"2026-12-0{i+1}T000000Z_{model}"
        folder.mkdir()
        runs.append(folder)
        table = t.origin_table(t.target_series(raw, task), task, "test")
        table.assign(sensor=s).to_csv(folder / "origins.csv", index=False, date_format=TIME_FORMAT)
        origin = table.origin[0]
        y = raw.temperature.to_numpy()[-96:]
        q = np.tile((y-96)[:, None], (1, 9))
        f = pd.DataFrame(dict(sensor=s, context="28d", origin=origin, step=range(1, 97),
                              status="ok", timestamp=idx[-96:], y=y))
        f[src.replay.QUANTILES] = q
        fh = write_raw_csv(f, folder / "forecasts.csv.gz")
        m = pd.DataFrame(window_metrics(y, q, t.QUANTILE_LEVELS, 96, t.REPORT_STEPS))
        m.assign(sensor=s, context="28d", origin=origin, status="ok", scale=96, context_steps=2688).to_csv(
            folder / "metrics.csv", index=False, date_format=TIME_FORMAT)
        when = f"2026-12-0{i+1}T00:00:00"
        record = dict(run_id=folder.name, model=model, model_params=src.parameters(model), model_info=src.PACKAGES,
                      versions=dict(python="3.13.3", numpy="2.3.5", pandas="2.3.3"), settings=src.replay.SETTINGS,
                      started_utc=when, finished_utc=when, runtime_s=0, context_days=[28],
                      validity_context_days=t.CONTEXT_DAYS, origin_stride=1, seed=0, trained=False, pooled=False,
                      covariates=None, task_set="seasons", period="test", tasks={s: dataclasses.asdict(task)},
                      code=dict(src.git_state(), dirty=False), snapshot=dict(id=net, manifest_sha256=digest),
                      forecasts_sha256=fh, metrics_sha256=sha256_file(folder / "metrics.csv"),
                      origins_sha256=sha256_file(folder / "origins.csv"),
                      counts={s: dict(candidates=1, valid=1, evaluated=1, reasons=dict(ok=1), undefined_scale=0,
                                      contexts={"28d": dict(ok=1, fallback=0, failed=0, crossed_steps=0,
                                                            crossed_indices=[])})})
        (folder / "run.json").write_text(json.dumps(record))
    return paths, runs


# Rehash the corrupted files as well to exercise semantic checks independently of the digest guard.
def test_season_replay(tmp_path, monkeypatch):
    paths, runs = sources(tmp_path, monkeypatch)
    networks, _, plan = src.population(*paths)
    cells, _ = src.load_runs(runs, networks)
    assert len(cells) == 2 < len(plan)
    assert cells["W0", "ag_snaive96", 28][0].MASE.tolist() == [1, 1, 1]
    with pytest.raises(ValueError):
        src.load_runs(runs*2, networks)
    folder = runs[0]
    path = folder / "run.json"
    r = json.loads(path.read_text())
    for k, v in dict(model="toto", model_info={}, seed=1, period="validation", origin_stride=2, tasks={},
                     context_days=[], model_params={}, code=dict(r["code"], dirty=True), covariates={},
                     forecasts_sha256="", origins_sha256="", metrics_sha256="", finished_utc="2025-01-01T00:00:00",
                     settings={}, versions={}, snapshot={}, task_set="january", validity_context_days=[28]).items():
        path.write_text(json.dumps({**r, k: v}))
        with pytest.raises((ValueError, KeyError)):
            src.load_runs(runs, networks)
    for file, field in [("forecasts.csv.gz", "forecasts_sha256"), ("metrics.csv", "metrics_sha256")]:
        source = folder / file
        backup = source.read_bytes()
        data = pd.read_csv(source)
        for changed in (data.iloc[:-1], pd.concat([data, data.iloc[:1]])):
            changed.to_csv(source, index=False)
            path.write_text(json.dumps({**r, field: sha256_file(source)}))
            with pytest.raises(ValueError):
                src.load_runs(runs, networks)
        source.write_bytes(backup)
    for name, col in [("metrics.csv", "MAE"), ("metrics.csv", "scale"), ("origins.csv", "coverage_7d"),
                      ("forecasts.csv.gz", "step"), ("forecasts.csv.gz", "y"), ("forecasts.csv.gz", "q0.1"),
                      ("forecasts.csv.gz", "timestamp"), ("forecasts.csv.gz", "status")]:
        file = folder / name
        before = file.read_bytes()
        df = pd.read_csv(file)
        df.loc[0, col] = "failed" if col == "status" else df.loc[1, col] if col in ("timestamp", "step") else 4321
        df.to_csv(file, index=False)
        path.write_text(json.dumps({**r, name.split(".")[0]+"_sha256": sha256_file(file)}))
        with pytest.raises(ValueError):
            src.load_runs(runs, networks)
        file.write_bytes(before)


# Compare every payload byte across both routes and both input orders, including unavailable jobs.
def test_season_routes(tmp_path, monkeypatch):
    pytest.importorskip("statsmodels")
    from scripts import make_report, season_report

    paths, runs = sources(tmp_path, monkeypatch)
    baseline = None
    for i, route in enumerate((season_report, make_report)):
        for j in range(2):
            out = tmp_path / f"report{i}{j}"
            args = ["report", "--snapshot", str(paths[0]), "--peer-snapshot", str(paths[1]),
                    "--out", str(out), "--runs", *map(str, runs[::1-2*j])]
            if i:
                args.extend(["--task-set", "seasons"])
            monkeypatch.setattr("sys.argv", args)
            route.main()
            folder, = out.iterdir()
            result = {f.name: f.read_bytes() for f in folder.iterdir()}
            assert b"incomplete" in result["fs.csv"] and b"absent" in result["monthly.csv"]
            if baseline is None:
                baseline = result
            assert baseline == result
            with pytest.raises(ValueError, match="FRESH"):
                route.main()
    for switch in [["--common-origins"], ["--fx"], ["--neighbours", "solar"], ["--as", "a", "b"],
                   ["--picks", "a", "b", "c"], ["--test", "a", "b", "c"]]:
        monkeypatch.setattr("sys.argv", args+switch)
        with pytest.raises(SystemExit):
            make_report.main()
    monkeypatch.setattr("sys.argv", args[:3]+args[5:])
    with pytest.raises(SystemExit):
        make_report.main()


# A refreshed digest cannot repair a shifted physical line number.
@pytest.mark.parametrize("file", ["metrics.csv", "forecasts.csv.gz"])
@pytest.mark.parametrize("position", [1, -1, "quoted"])
def test_season_blank_lines(tmp_path, monkeypatch, file, position):
    import gzip

    paths, runs = sources(tmp_path, monkeypatch)
    networks, _, _ = src.population(*paths)
    folder = runs[0]
    table = folder / file
    compressed = file.endswith(".gz")
    raw = gzip.decompress(table.read_bytes()) if compressed else table.read_bytes()
    lines = raw.splitlines(keepends=True)
    if position == "quoted":
        # A quoted numeric field can span physical lines yet parse as the original float.
        col = lines[0].strip().split(b",").index(b"y" if compressed else b"scale")
        fields = lines[1].split(b",")
        fields[col] = b'"' + fields[col] + b'\n\n"'
        lines[1] = b",".join(fields)
    else:
        lines.insert(position, b"\n")
    raw = b"".join(lines)
    table.write_bytes(gzip.compress(raw, mtime=0) if compressed else raw)
    record = folder / "run.json"
    r = json.loads(record.read_text())
    r[file.split(".")[0]+"_sha256"] = sha256_file(table)
    record.write_text(json.dumps(r))
    with pytest.raises(ValueError):
        src.load_runs(runs, networks)


# Two valid inputs may arrive in different column orders. Check both concatenated ledgers.
def test_season_ledger_columns(tmp_path, monkeypatch):
    from benchmark import seasons

    paths, runs = sources(tmp_path, monkeypatch)
    networks, _, _ = src.population(*paths)
    folder = runs[1]
    record = folder / "run.json"
    r = json.loads(record.read_text())
    for name in ("metrics", "forecasts"):
        path = folder / ("metrics.csv" if name == "metrics" else "forecasts.csv.gz")
        data = pd.read_csv(path)
        data["status"] = "failed"
        data[list(src.replay.QUANTILES if name == "forecasts" else src.METRICS)] = np.nan
        data[data.columns[::-1]].to_csv(path, index=False)
        r[name+"_sha256"] = sha256_file(path)
    r["counts"]["W1"]["contexts"]["28d"].update(ok=0, failed=1)
    record.write_text(json.dumps(r))
    cells, _ = src.load_runs(runs, networks)
    seasons.ledger(tmp_path, cells)
    for name in ("sources.csv", "failures.csv"):
        saved = pd.read_csv(tmp_path / name)
        assert saved.sensor.tail(3).tolist() == ["W1"] * 3
        assert saved.status.tail(3).eq("failed").all()
        assert saved.context_steps.tail(3).eq(2688).all() and saved.MAE.tail(3).isna().all()


# Reject protected destinations before reading scores, including redirected ancestors.
@pytest.mark.parametrize("target", ["snapshot", "peer", "source", "checkout", "redirect"])
def test_season_report_destination(tmp_path, monkeypatch, target):
    from benchmark import seasons, snapshot

    paths, runs = sources(tmp_path, monkeypatch)
    link = tmp_path / "redirect"
    link.symlink_to(runs[0], target_is_directory=True)
    root = dict(snapshot=paths[0], peer=paths[1], source=runs[0], checkout=snapshot.PROJECT_ROOT,
                redirect=link)[target]

    def unexpected(*args):
        pytest.fail("unsafe destination reached input replay")

    monkeypatch.setattr(src, "population", unexpected)
    with pytest.raises(ValueError, match="PROTECTED"):
        seasons.build(*paths, runs, root / "new" / "report")


# A CLI refusal must precede even a local model build.
@pytest.mark.parametrize("target", ["snapshot", "checkout", "redirect"])
def test_season_harness_destination(tmp_path, monkeypatch, target):
    from benchmark import snapshot
    from scripts import run_harness as cli

    paths, _ = sources(tmp_path, monkeypatch)
    link = tmp_path / "redirect"
    link.symlink_to(paths[0], target_is_directory=True)
    root = dict(snapshot=paths[0], checkout=snapshot.PROJECT_ROOT, redirect=link)[target]

    def unexpected():
        pytest.fail("unsafe destination reached model construction")

    monkeypatch.setitem(cli.BASELINES, "ag_naive", dataclasses.replace(cli.BASELINES["ag_naive"], build=unexpected))
    monkeypatch.setattr("sys.argv", ["run", "--snapshot", str(paths[0]), "--task-set", "seasons",
                                    "--contexts", "28", "--sensors", "W0", "--model", "ag_naive",
                                    "--out", str(root / "new" / "run")])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


# Direct callers can supply an explicit run identifier. Check the actual destination too.
@pytest.mark.parametrize("override", [False, True])
def test_season_runner_destination(tmp_path, monkeypatch, override):
    from benchmark.runner import run

    paths, _ = sources(tmp_path, monkeypatch)
    roster, _ = t.task_set("seasons", paths[0])
    out = tmp_path if override else paths[0] / "new"
    run_id = str(paths[0] / "nested") if override else None

    def unexpected(*args):
        pytest.fail("unsafe destination reached prediction")

    with pytest.raises(ValueError, match="PROTECTED"):
        run(unexpected, "ag_naive", paths[0], out, tasks=roster, context_days=(28,),
            run_id=run_id, task_set="seasons")


# Source manifests describe prediction jobs. The report itself runs under a separate interpreter.
def test_season_reporting_environment(tmp_path, monkeypatch):
    import platform
    from benchmark import seasons

    statsmodels = pytest.importorskip("statsmodels")
    scipy = pytest.importorskip("scipy")
    paths, runs = sources(tmp_path, monkeypatch)
    directory = seasons.build(*paths, runs, tmp_path / "report")
    saved = json.loads((directory / "provenance.json").read_text())
    assert saved["reporting_environment"] == dict(python=platform.python_version(), numpy=np.__version__,
                                                 pandas=pd.__version__, scipy=scipy.__version__,
                                                 statsmodels=statsmodels.__version__)
    for folder in runs:
        assert saved["runs"][folder.name]["record"] == json.loads((folder / "run.json").read_text())


# Drift in the reporting process must stop before replay even when every supplied pin matches.
@pytest.mark.parametrize("name", ["python", "numpy", "pandas", "scipy", "statsmodels"])
def test_season_reporting_drift(tmp_path, monkeypatch, name):
    import platform
    from benchmark import seasons

    pytest.importorskip("statsmodels")
    paths, runs = sources(tmp_path, monkeypatch)
    if name == "python":
        monkeypatch.setattr(platform, "python_version", lambda: "3.13.4")
    else:
        monkeypatch.setattr(pytest.importorskip(name), "__version__", "99.0.0")

    def unexpected(*args):
        pytest.fail("version drift reached replay")

    out = tmp_path / "report"
    monkeypatch.setattr(src, "load_runs", unexpected)
    with pytest.raises(ValueError, match="REPORTING ENVIRONMENT.*" + name):
        seasons.build(*paths, runs, out)
    assert not out.exists()
