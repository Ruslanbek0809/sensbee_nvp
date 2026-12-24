# Tests for the baseline forecasters in benchmark/models on short synthetic series:
# - output shape and finite values
# - batch independence (an origin forecast alone equals the same origin inside a batch)
# - Theta as a point forecaster
# - ETS without the season and without AutoGluon's silent fallback
# - exact seasonal naive on a periodic series
# - the seasonal average over the week (ag_savg672) as the mean of the 4 same weekday-slots, by hand
# Run only where AutoGluon and statsforecast are installed (the bench venv).

import numpy as np
import pytest

pytest.importorskip("autogluon.timeseries")
pytest.importorskip("statsforecast")

from benchmark.models import BASELINES  # noqa: E402
from benchmark.tasks import HORIZON, QUANTILE_LEVELS  # noqa: E402


@pytest.mark.parametrize("name", list(BASELINES))
def test_baseline_shape_finite_and_batch_independent(name, make_contexts):
    days = min(d for d in BASELINES[name].contexts if d >= 7)
    forecaster, params = BASELINES[name].build()
    contexts = make_contexts(3, days)

    batch, status = forecaster(contexts, HORIZON, QUANTILE_LEVELS, 0)
    alone, _ = forecaster([contexts[1]], HORIZON, QUANTILE_LEVELS, 0)

    assert batch.shape == (3, HORIZON, len(QUANTILE_LEVELS)) and status == ["ok"] * 3
    assert np.isfinite(batch).all()
    np.testing.assert_allclose(alone[0], batch[1], rtol=1e-9, atol=1e-9)
    assert "point_only" in params


def test_theta_is_scored_as_a_point_forecaster(make_contexts):
    forecaster, params = BASELINES["ag_theta"].build()
    quantiles, _ = forecaster(make_contexts(2, 7), HORIZON, QUANTILE_LEVELS, 0)
    assert params["point_only"] is True
    assert np.ptp(quantiles, axis=-1).max() == 0  # every quantile is the same value: Theta's own forecast


def test_ets_has_no_season_and_no_silent_fallback(make_contexts):
    forecaster, params = BASELINES["ag_ets"].build()
    hyperparameters = params["hyperparameters"]
    assert hyperparameters["model"] == "ZZN"
    assert hyperparameters["use_fallback_model"] is False and hyperparameters["max_ts_length"] is None

    tiny = make_contexts(1, 1)[0].iloc[-5:]  # ETS can't fit 5 values ("tiny datasets")
    with pytest.raises(Exception):
        forecaster([tiny], HORIZON, QUANTILE_LEVELS, 0)


def test_seasonal_naive_96_repeats_the_last_day_of_a_periodic_series(make_contexts):
    forecaster, _ = BASELINES["ag_snaive96"].build()
    context = make_contexts(1, 8, noise=0.0)[0]
    quantiles, _ = forecaster([context], HORIZON, QUANTILE_LEVELS, 0)
    np.testing.assert_allclose(quantiles[0, :, QUANTILE_LEVELS.index(0.5)], context.to_numpy()[-96:], atol=1e-9)


# Seasonal average (protocol P3, audit F-04) by hand: on a 28-day context (4 weeks of 672 steps), forecast step k is
# the mean of the 4 values at the same weekday-slot 1, 2, 3 and 4 weeks before it, i.e. positions k, 672 + k,
# 1344 + k and 2016 + k of the context. Point-only: every quantile is that mean (not the median of the 4 values).
def test_seasonal_average_672_is_the_mean_of_the_last_four_same_weekday_slots(make_contexts):
    forecaster, params = BASELINES["ag_savg672"].build()
    context = make_contexts(1, 28, noise=1.0)[0]
    quantiles, _ = forecaster([context], HORIZON, QUANTILE_LEVELS, 0)
    weeks = context.to_numpy().reshape(4, 672)[:, :HORIZON]
    assert params["point_only"] is True and params["hyperparameters"]["seasonal_period"] == 672
    assert BASELINES["ag_savg672"].contexts == (28,)
    np.testing.assert_allclose(quantiles[0], np.repeat(weeks.mean(axis=0)[:, None], len(QUANTILE_LEVELS), 1),
                               rtol=1e-12, atol=1e-12)
    assert np.abs(np.median(weeks, axis=0) - weeks.mean(axis=0)).max() > 0.1  # the mean, not the median, is checked


# Exercise the harness selection without constructing any of the pinned models.
def test_onboarding_contexts_require_explicit_selection(monkeypatch):
    from dataclasses import replace
    import sys
    from unittest.mock import patch

    from scripts import run_harness as cli

    extra = (3, 4, 5, 10)
    short = (1, 2, 3, 4, 5, 7, 10, 14)
    expected = {name: extra for name in ("chronos2", "chronos_bolt_base", "timesfm25", "tirex", "moirai2_small")}
    expected["mask0_chronos2"] = short
    defaults = {
        "chronos2": (1, 2, 7, 14, 28, 56, 85),
        "chronos_bolt_base": (1, 2, 7, 14, 28),
        "timesfm25": (1, 2, 7, 14, 28, 56, 85, 169),
        "tirex": (1, 2, 7, 14, 28),
        "moirai2_small": (1, 2, 7, 14, 28),
        "mask0_chronos2": (28,),
    }
    assert defaults.keys() <= (cli.ZERO_SHOT.keys() | cli.MASKED.keys())
    for registry in (cli.ZERO_SHOT, cli.MASKED, cli.BASELINES, cli.TRAINED, cli.TUNED, cli.FINETUNED, cli.LLMTIME):
        for name, spec in registry.items():
            assert spec.extra_contexts == expected.get(name, ())
            if name not in expected:
                continue
            assert set(spec.contexts).isdisjoint(spec.extra_contexts)
            monkeypatch.setitem(registry, name, replace(spec, build=lambda *args: (object(), {})))
            argv = ["run_harness", "--snapshot", ".", "--out", ".", "--model", name]
            if name in cli.MASKED:
                argv += ["--mask-threshold", "0.3", "--covariates", "cal_open", "--sensors", "EISHALLE"]
            with patch.object(cli, "run", autospec=True) as run, patch.object(cli, "summarize", autospec=True):
                monkeypatch.setattr(sys, "argv", argv)
                cli.main()
                assert run.call_args.kwargs["context_days"] == defaults[name]
                requested = (28, *expected[name])
                monkeypatch.setattr(sys, "argv", [*argv, "--contexts", *map(str, requested)])
                cli.main()
                assert run.call_args.kwargs["context_days"] == requested


# The seasonal report refuses a run whose settings differ from season_inputs.parameters(). Both sides must describe
# the same worker setting, and the forecasts must not depend on it.
@pytest.mark.parametrize("name", ["ag_savg672", "sf_mstl_arima"])
def test_the_worker_count_is_shared_and_changes_no_forecast(name, make_contexts, monkeypatch):
    from benchmark import season_inputs
    from benchmark.models import autogluon_models, statsforecast_models
    contexts, results = make_contexts(3, 14 if name == "sf_mstl_arima" else 28), []
    forecaster, params = BASELINES[name].build()
    assert season_inputs.parameters(name) == params
    results.append(forecaster(contexts, HORIZON, QUANTILE_LEVELS, 0)[0])
    for module in (autogluon_models, statsforecast_models):
        monkeypatch.setattr(module, "worker_count", lambda: 1)
    forecaster, single = BASELINES[name].build()
    assert single != params
    results.append(forecaster(contexts, HORIZON, QUANTILE_LEVELS, 0)[0])
    np.testing.assert_array_equal(*results)
