# Shared helpers for the benchmark tests, as fixtures:
# - synthetic daily-periodic contexts
# - the deciles of AutoGluon's own wrapper for a model (the cross-check for the zero-shot adapters, bench venv only)
# - the zero-shot forecasters, built once per test session
# - two synthetic halls over two seasons, shaped like the October snapshot (the January hall rules, P1)
# - a small snapshot with stored harness runs of the three service recipes, for the feedback bands

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from benchmark.tasks import HORIZON, QUANTILE_LEVELS

PATTERN = 10 + 5 * np.sin(np.arange(96) * 2 * np.pi / 96)
BUILT: dict = {}


# n daily-periodic contexts of `days` days with a little noise, each with its own noise and end time.
def _contexts(n: int, days: int, noise: float = 0.3) -> list[pd.Series]:
    out = []
    for i in range(n):
        rng = np.random.default_rng(i)
        index = pd.date_range("2026-01-01", periods=days * 96, freq="15min") + pd.Timedelta(hours=6 * i)
        values = np.tile(np.roll(PATTERN, -24 * i), days) + rng.normal(0, noise, days * 96)
        out.append(pd.Series(values, index=index))
    return out


# Deciles of AutoGluon's own wrapper for one model on the given contexts (no fitting: a zero-shot model only loads).
def _autogluon_deciles(model: str, hyperparameters: dict, contexts: list[pd.Series], path: Path) -> np.ndarray:
    pytest.importorskip("autogluon.timeseries")
    from autogluon.timeseries import TimeSeriesPredictor

    from benchmark.models.autogluon_models import _batch_frame
    from benchmark.snapshot import BUCKET_FREQ
    data = _batch_frame(contexts)
    predictor = TimeSeriesPredictor(prediction_length=HORIZON, freq=BUCKET_FREQ, quantile_levels=list(QUANTILE_LEVELS),
                                    path=str(path), verbosity=0, log_to_file=False)
    predictor.fit(data, hyperparameters={model: hyperparameters}, enable_ensemble=False, skip_model_selection=True)
    predictions = predictor.predict(data)
    return np.stack([predictions.loc[f"{i:06d}", [str(q) for q in QUANTILE_LEVELS]].to_numpy(dtype=float)
                     for i in range(len(contexts))])


# The forecaster and parameters of one zero-shot model (benchmark/models ZERO_SHOT), built once per test session.
# Skips the test if the model's weights aren't in the local Hugging Face cache or its package is missing.
# So no test downloads anything.
def _zero_shot(name: str) -> tuple:
    from huggingface_hub import try_to_load_from_cache

    from benchmark.models import ZERO_SHOT
    model_id, revision, filename = ZERO_SHOT[name].weights
    if not isinstance(try_to_load_from_cache(model_id, filename, revision=revision), str):
        pytest.skip(f"{model_id} at {revision} is not in the local Hugging Face cache")
    if name not in BUILT:
        try:
            BUILT[name] = ZERO_SHOT[name].build()
        except ImportError as exc:
            pytest.skip(f"{name}: {exc}")
    return BUILT[name]


# make_contexts(n, days): n synthetic contexts (see _contexts).
@pytest.fixture
def make_contexts():
    return _contexts


# autogluon_deciles(model, hyperparameters, contexts, path): AutoGluon's deciles (see _autogluon_deciles).
@pytest.fixture
def autogluon_deciles():
    return _autogluon_deciles


# zero_shot(name): (forecaster, parameters) of a zero-shot model, built once (see _zero_shot).
@pytest.fixture
def zero_shot():
    return _zero_shot


# {UTC date: 56 nonzero buckets} for every date from first to last, except the closed ones.
def _days(first: str, last: str, closed: tuple[str, ...] = ()) -> dict[pd.Timestamp, int]:
    return {day: 56 for day in pd.date_range(first, last) if day not in pd.DatetimeIndex(closed)}


# Nonzero 15-min buckets per UTC date of two synthetic halls, shaped like the October snapshot (counts read from it):
# - both: a test day on 2025-07-08 (Eishalle a full day of 56 buckets, Schwimmhalle 1 bucket), a 9-bucket opening day
#   on 2025-10-10, full days from 2025-10-11;
# - "swim" (Schwimmhalle): open to 2026-05-16 (closed 2026-01-01 and 05-14), the trickle days of late May, the stray
#   days 2026-09-08 and 09-17 (9 buckets each), full days again from 2026-09-19 (or from `reopen`) to 2027-01-09;
#   plus one full day alone on 2026-08-10 (not in the snapshot; like Eishalle's 2025-07-08 test day, a lone open day);
# - "ice" (Eishalle): open to 2026-03-28 (closed 2026-01-01 and 02-27..03-01), then one count on 2026-09-29, and full
#   days from `reopen` when given.
def _hall_days(hall: str, reopen: Optional[str] = None) -> dict[pd.Timestamp, int]:
    counts = {pd.Timestamp("2025-07-08"): 1 if hall == "swim" else 56, pd.Timestamp("2025-10-10"): 9}
    if hall == "swim":
        counts.update(_days("2025-10-11", "2026-05-16", closed=("2026-01-01", "2026-05-14")))
        counts.update({pd.Timestamp(day): n for day, n in (
            ("2026-05-18", 9), ("2026-05-20", 9), ("2026-05-21", 11), ("2026-05-22", 14), ("2026-05-26", 26),
            ("2026-05-28", 10), ("2026-05-29", 16), ("2026-08-10", 56), ("2026-09-08", 9), ("2026-09-17", 9))})
        counts.update(_days(reopen or "2026-09-19", "2027-01-09"))
    else:
        counts.update(_days("2025-10-11", "2026-03-28",
                            closed=("2026-01-01", "2026-02-27", "2026-02-28", "2026-03-01")))
        counts[pd.Timestamp("2026-09-29")] = 1
        if reopen is not None:
            counts.update(_days(reopen, "2027-01-09"))
    return counts


# Raw hall rows: one visitors_total row per 15-min bucket in [start, until), value 5 in the first `counts[date]`
# buckets from 06:00 UTC of each date, 0 elsewhere. Rows every 15 minutes, so the fill rule changes nothing.
def _hall_raw(counts: dict[pd.Timestamp, int], until: str = "2027-01-10", start: str = "2025-07-08") -> pd.DataFrame:
    times = pd.date_range(start, until, freq="15min", inclusive="left")
    days = times.normalize()
    slot = ((times - days) // pd.Timedelta("15min")).to_numpy()
    n = np.array([counts.get(day, 0) for day in days])
    return pd.DataFrame({"created_at": times, "visitors_total": np.where((slot >= 24) & (slot < 24 + n), 5.0, 0.0)})


# hall_days(hall, reopen=None): per-date nonzero bucket counts of a synthetic hall (see _hall_days).
@pytest.fixture
def hall_days():
    return _hall_days


# hall_raw(counts, until=..., start=...): raw rows of a synthetic hall (see _hall_raw).
@pytest.fixture
def hall_raw():
    return _hall_raw


# Deciles of the standard normal distribution.
NORMAL = np.array([-1.2815515655, -0.8416212336, -0.5244005127, -0.2533471031, 0.0,
                   0.2533471031, 0.5244005127, 0.8416212336, 1.2815515655])


# A model double: yesterday's values with a fixed normal band that is too narrow. It reads nothing but its context
# and, when given, the sun column of its covariate window.
def _double(contexts: list[pd.Series], horizon: int, levels: tuple[float, ...], seed: int,
            covariates: Optional[list[pd.DataFrame]] = None) -> tuple[np.ndarray, list[str]]:
    out = []
    for i, context in enumerate(contexts):
        point = context.to_numpy(dtype=float)[-96:]
        if covariates is not None:
            point = point + 0.001 * covariates[i]["solar_elevation"].to_numpy()[-horizon:]
        out.append(point[:, None] + NORMAL[None, :])
    return np.stack(out), ["ok"] * len(contexts)


# Raw rows of two stations and a hall, 2026-01-01 to 2026-04-28 at 15 min (naive UTC):
# - temperatures: a daily sine with noise. AAA has a 2-hour gap on 2026-03-12 and one on 2026-04-08;
# - the hall opens on 2026-01-10 (closed on Mondays), 07:00-19:00 UTC, and only sends events while people are inside.
#   It sends nothing during its outage from 2026-04-20 08:30 to 2026-04-21 15:00.
def _world_frames() -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(7)
    times = pd.date_range("2026-01-01", "2026-04-28", freq="15min", inclusive="left")
    slot = (times.hour * 4 + times.minute // 15).to_numpy()
    frames = {}
    for name, offset in (("AAA_STATION", 0.0), ("BBB_STATION", 1.5)):
        values = 10 + offset + 5 * np.sin(slot * 2 * np.pi / 96) + rng.normal(0, 1, len(times))
        keep = np.ones(len(times), dtype=bool)
        if name == "AAA_STATION":
            for gap in (pd.Timestamp("2026-03-12 03:00"), pd.Timestamp("2026-04-08 03:00")):
                keep &= ~((times >= gap) & (times < gap + pd.Timedelta("2h")))
        frames[name] = pd.DataFrame({"created_at": times[keep], "temperature": values[keep]})
    is_open = ((times >= "2026-01-10") & (times.weekday != 0) & (slot >= 28) & (slot < 76)
               & ~((times >= "2026-04-20 08:30") & (times < "2026-04-21 15:00")))
    first = np.zeros(len(times), dtype=bool)
    first[0] = True  # one early zero row, so the hall's record starts with the others
    visitors = np.where(is_open, np.maximum(1, np.round(20 + rng.normal(0, 6, len(times)))), 0.0)
    keep = is_open | first
    frames["HALL"] = pd.DataFrame({"created_at": times[keep], "visitors_total": visitors[keep]})
    return frames


# The snapshot, four harness runs per period (the three recipes and chronos2+sun), three widened validation runs, the
# source inventory and the outage facts, all through the real writer and runner. Validation is 1 to 29 March 2026,
# test 29 March (the change to summer time) to 26 April.
@pytest.fixture(scope="session")
def feedback_files(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    from benchmark import runner, tasks
    from benchmark.bands import widened_forecaster
    from benchmark.models import CHRONOS2
    from benchmark.models.mask_models import recent_mask_forecaster
    from benchmark.snapshot import sha256_file, write_raw_csv

    root = tmp_path_factory.mktemp("feedback")
    snapshot, results = root / "snapshot", root / "results"
    sensors = {}
    for name, frame in _world_frames().items():
        digest = write_raw_csv(frame, snapshot / f"raw/{name}.csv.gz")
        sensors[name] = {"file": f"raw/{name}.csv.gz", "sha256": digest}
    (snapshot / "manifest.json").write_text(json.dumps(
        {"snapshot_id": "sensbee-2026-04-28", "until": "2026-04-28T00:00:00", "sensors": sensors}))
    outage = ("2026-04-20 08:30", "2026-04-21 15:00", "stream silent")
    roster = {name: tasks.SensorTask("temperature", "AVG", "regular", "2026-03-29", "2026-04-26")
              for name in ("AAA_STATION", "BBB_STATION")}
    roster["HALL"] = tasks.SensorTask("visitors_total", "MAX", "visitors", "2026-03-29", "2026-04-26", (outage,))
    weather, hall = {k: v for k, v in roster.items() if v.kind == "regular"}, {"HALL": roster["HALL"]}
    params = {"library": "chronos-forecasting", "model_id": CHRONOS2[0], "revision": CHRONOS2[1], "device": "cpu",
              "dtype": "float32", "batch_size": 256, "context_length": 8192, "cross_learning": False,
              "torch_threads": 5, "point_only": False}
    mask, mask_params = recent_mask_forecaster(lambda: (_double, params), 0.3, "chronos2")
    recent = "mask0_chronos2_recent_t0.3"
    sources = {"runs": [], "fixed": []}
    code = {"dirty": False, "commit": "a" * 40, "repo": "sensbee_nvp"}
    with patch.object(tasks, "TASKS", roster), patch.object(runner, "git_state", autospec=True, return_value=code):
        def stored(kind: str, recipe: str, period: str, forecaster, own: dict, contexts: tuple, model_params: dict,
                   model: str, inputs: Optional[str]) -> None:
            run_id = f"{period}_{model}"
            runner.run(forecaster, model, snapshot, results, tasks=own, period=period, context_days=contexts,
                       run_id=run_id, model_params=model_params, covariates=inputs)
            files = {f: sha256_file(results / run_id / f)
                     for f in ("run.json", "metrics.csv", "origins.csv", "forecasts.csv.gz")}
            sources[kind].append({"recipe": recipe, "period": period, "run": run_id, "files": files})

        for period in ("validation", "test"):
            stored("runs", "chronos2", period, _double, roster, (1, 7, 28), params, "chronos2", None)
            stored("runs", "chronos2+stations", period, _double, weather, (1, 7, 28), params, "chronos2+stations",
                   "stations")
            stored("runs", "chronos2+sun", period, _double, weather, (1, 7, 28), params, "chronos2+sun", "sun")
            stored("runs", recent, period, mask, hall, (28,), mask_params, recent, None)
        stored("fixed", "chronos2", "validation", widened_forecaster(_double, 1.2), roster, (28,),
               {**params, "band_factor": 1.2}, "chronos2_w1.2", None)
        stored("fixed", "chronos2+stations", "validation", widened_forecaster(_double, 1.19), weather, (28,),
               {**params, "band_factor": 1.19}, "chronos2+stations_w1.19", "stations")
        stored("fixed", recent, "validation", widened_forecaster(mask, 1.12), hall, (28,),
               {**mask_params, "band_factor": 1.12}, f"{recent}_w1.12", None)
    (root / "sources.json").write_text(json.dumps(sources))
    fact = {"sensors": ["HALL"], "start": outage[0], "end": outage[1], "known_at": "2026-04-20 20:00",
            "end_known_at": "2026-04-21 16:00", "reason": "stream silent", "evidence": "synthetic log"}
    (root / "availability.json").write_text(json.dumps({"snapshot_id": "sensbee-2026-04-28", "outages": [fact]}))
    return SimpleNamespace(root=root, snapshot=snapshot, results=results, sources=root / "sources.json",
                           availability=root / "availability.json", roster=roster, double=_double,
                           mask=mask, recent=recent, frames=_world_frames, fact=fact, params=params, mask_params=mask_params)


# feedback_files with its sensors as the benchmark's tasks, for one test.
@pytest.fixture
def feedback_world(feedback_files: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    from benchmark import tasks
    monkeypatch.setattr(tasks, "TASKS", feedback_files.roster)
    return feedback_files
