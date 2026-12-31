# Offline adapter checks with small files and stand-ins for the native model APIs.
# These check the wrapper's axes, flags and origin isolation without loading a checkpoint.
import hashlib
import json
import random
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from benchmark.models import ZERO_SHOT, contemporary as c
from benchmark.tasks import QUANTILE_LEVELS

NAMES = ("timestral", "chronos3", "timesfm3", "tirex2", "toto2")


# Tiny files stand in for the two pinned payloads. An unrelated local file must never reach a loader.
@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    weights = b"tiny weights"
    config = b'{"patch_size":32}'
    (tmp_path / "model.safetensors").write_bytes(weights)
    (tmp_path / "config.json").write_bytes(config)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return tmp_path, dict(weight_sha256=hashlib.sha256(weights).hexdigest(),
                          config_sha256=hashlib.sha256(config).hexdigest())


# Check actual bytes, including a same-size substitution, before importing a native library.
@pytest.mark.parametrize("change", ["weight", "config", "pickle", "link", "online"])
def test_checkpoint_refused_before_loading(change, checkpoint, monkeypatch):
    folder, digests = checkpoint
    spec = replace(c.CONTEMPORARY["timestral"], **digests)
    monkeypatch.setattr(c, "_verify_package", Mock(side_effect=AssertionError("EXPECTED CHECKPOINT REFUSAL FIRST")))
    assert c._checkpoint(folder, spec) == folder.resolve()
    if change == "weight":
        (folder / "model.safetensors").write_bytes(b"fake weights")
    elif change == "config":
        (folder / "config.json").write_bytes(b'{"patch_size":64}')
    elif change == "pickle":
        (folder / "pytorch_model.bin").write_bytes(b"other")
    elif change == "link":
        weights = folder / "model.safetensors"
        weights.rename(folder / "NOTICE")
        weights.symlink_to(folder / "NOTICE")
    else:
        monkeypatch.delenv("HF_HUB_OFFLINE")
    with pytest.raises(ValueError):
        spec.build(folder)


# Two releases can identify themselves as timesfm 3.0.2. Only the inspected source has the required backend.
def test_source_commit_and_version(checkpoint, monkeypatch):
    folder, digests = checkpoint
    loader = Mock(side_effect=AssertionError("UNVERIFIED PACKAGE REACHED LOADER"))
    spec = replace(c.CONTEMPORARY["timesfm3"], load=loader, **digests)
    dist = SimpleNamespace(version="3.0.2", read_text=lambda name: json.dumps({"vcs_info": {"commit_id": "wrong"}}))
    monkeypatch.setattr(c, "distribution", lambda name: dist)
    with pytest.raises(ValueError, match="COMMIT"):
        spec.build(folder)
    dist.read_text = lambda name: json.dumps({"vcs_info": {"commit_id": spec.source_commit}})
    c._verify_package(spec)
    dist.version = "3.0.1"
    with pytest.raises(ValueError, match="VERSION"):
        spec.build(folder)
    loader.assert_not_called()


# The native fixture reports crossings and negative values. Neither sorting nor clipping belongs in the adapter.
def _native(monkeypatch, name, torch):
    backbone = torch.nn.Identity()
    wrapper = SimpleNamespace(model=backbone)
    if name == "toto2":
        wrapper = backbone
    loader = Mock(return_value=wrapper)
    call = Mock()
    levels = list(QUANTILE_LEVELS)
    if name == "timestral":
        wrapper.quantile_levels = tuple(sorted(levels + [0.01, 0.99] + [i / 100 for i in range(5, 100, 10)]))
        wrapper.forecast = call
        api = SimpleNamespace(TimestralForecaster=SimpleNamespace(from_pretrained=loader))
        monkeypatch.setitem(sys.modules, "timestral", api)
    elif name == "chronos3":
        wrapper.quantiles = sorted([i / 100 for i in range(1, 100)] + [0.001, 0.005, 0.995, 0.999])
        wrapper.predict_quantiles = call
        api = SimpleNamespace(Chronos3Pipeline=SimpleNamespace(from_pretrained=loader))
        monkeypatch.setitem(sys.modules, "chronos", api)
    elif name == "timesfm3":
        wrapper.config = SimpleNamespace(quantiles=levels)
        wrapper.predict = call
        api = SimpleNamespace(TimesFM3Forecaster=SimpleNamespace(from_pretrained=loader))
        monkeypatch.setitem(sys.modules, "timesfm3", SimpleNamespace(torch=api))
        monkeypatch.setitem(sys.modules, "timesfm3.torch", api)
    elif name == "tirex2":
        backbone.quantiles = torch.tensor(levels)
        backbone.context_len = 2048
        wrapper.forecast = call
        monkeypatch.setitem(sys.modules, "tirex2", SimpleNamespace(load_model=loader, TimeseriesType=SimpleNamespace))
    else:
        backbone.output_head = SimpleNamespace(knots=levels)
        backbone.forecast = call
        monkeypatch.setitem(sys.modules, "toto2", SimpleNamespace(Toto2Model=SimpleNamespace(from_pretrained=loader)))
    return wrapper, backbone, loader, call


# Patch only the unavailable packages and their installed metadata. The complete builder and outer loop still run.
@pytest.mark.parametrize("name", NAMES)
def test_native_deciles_and_single_origin_calls(name, checkpoint, monkeypatch, make_contexts):
    torch = pytest.importorskip("torch")
    folder, hashes = checkpoint
    spec = replace(c.CONTEMPORARY[name], **hashes)
    model, backbone, load, call = _native(monkeypatch, name, torch)
    monkeypatch.setattr(c, "_verify_package", lambda spec: None)
    forecast, params = spec.build(folder)
    assert load.call_count == 1 and load.call_args.args[0] == str(folder.resolve())
    assert load.call_args.kwargs.get("device", load.call_args.kwargs.get("device_map", "cpu")) == "cpu"
    if name == "timestral":
        assert load.call_args.kwargs["quantile_real_cap_k"] == 0
    assert not backbone.training and params["point_only"] is False
    assert params["expected_history_steps"] == (2048 if name == "tirex2" else 2688)
    assert json.loads(json.dumps(params))["revision"] == spec.revision
    contexts = make_contexts(2, 28)
    expected = np.arange(96 * 9, dtype=np.float32).reshape(96, 9)[:, ::-1].copy() - 500
    draws = []

    # Give each API its own native layout and check exactly what arrived from the runner.
    def predict(values, **kw):
        assert torch.is_inference_mode_enabled()
        draws.append((random.random(), np.random.random(), torch.rand(1).item()))
        pos = len(draws) - 1
        series = contexts[pos].to_numpy(dtype=np.float32)
        y = expected + pos
        if name == "timestral":
            np.testing.assert_array_equal(values, series[None, None])
            assert not kw["clip_nonnegative"] and not kw["symmetric_averaging"]
            assert kw["prediction_length"] == 96
            full = torch.full((1, 1, 96, 21), -999.0)
            for j, level in enumerate(QUANTILE_LEVELS):
                full[0, 0, :, model.quantile_levels.index(level)] = torch.tensor(y[:, j])
            return SimpleNamespace(quantiles=full, quantile_levels=model.quantile_levels)
        if name == "chronos3":
            assert len(values) == 1 and kw["batch_size"] == 1 and kw["context_length"] == 2688
            np.testing.assert_array_equal(values[0], series)
            for flag in ("cross_learning", "context_upsampling", "clip_nonnegative", "snap_integers",
                         "symmetric_averaging", "trend_differencing"):
                assert kw[flag] is False
            assert kw["nan_context_fallback"] is None and kw["prediction_length"] == 96
            assert tuple(kw["quantile_levels"]) == QUANTILE_LEVELS
            return [torch.tensor(y[None])], [torch.zeros(1, 96)]
        if name == "timesfm3":
            np.testing.assert_array_equal(values, series)
            assert kw["return_quantiles"] and kw["horizon"] == 96 and kw["padding_mode"] == "none"
            assert not any(kw[k] for k in ("use_symmetric_averaging", "make_positive", "sort_quantiles", "use_znorm"))
            return SimpleNamespace(quantiles=y)
        if name == "tirex2":
            assert len(values) == 1 and kw["batch_size"] == 1 and kw["prediction_length"] == 96
            assert values[0].past_covariates is values[0].future_covariates is None
            np.testing.assert_array_equal(values[0].target.numpy(), series[None])
            assert not kw["tta_sign_flip"] and not kw["tta_diff"] and kw["pad_context"]
            return [y.T[None]]
        np.testing.assert_array_equal(values["target"].numpy(), series[None, None])
        assert values["target_mask"].all() and values["series_ids"].shape == (1, 1)
        assert not kw["has_missing_values"] and kw["decode_block_size"] == 768 and kw["horizon"] == 96
        assert kw["quantile_real_cap_k"] == kw["scaler_fallback_min_obs"] == 0
        return torch.tensor(y.T[:, None, None])

    call.side_effect = predict
    out, status = forecast(contexts, 96, QUANTILE_LEVELS, 0)
    assert status == ["ok", "ok"] and len(draws) == 2 and draws[0] == draws[1]
    np.testing.assert_array_equal(out, np.stack([expected, expected + 1]))


# A missing native decile would silently enable interpolation in the Chronos API.
@pytest.mark.parametrize("change", ["missing", "duplicate"])
def test_refuse_non_native_levels(change):
    trained = sorted([i / 100 for i in range(1, 100)] + [0.001, 0.005, 0.995, 0.999])
    index = trained.index(0.5)
    if change == "missing":
        trained[index] = 0.501
    else:
        trained[index - 1] = 0.5
    with pytest.raises(ValueError, match="QUANTILES"):
        c._deciles(trained, 103)


# A malformed origin or a failed native call must never be scored as an ok or fallback forecast.
@pytest.mark.parametrize("change", [
    "short", "gap", "nan", "horizon", "levels", "seed", "shape", "inf", "error", "input_bound", "output_bound",
])
def test_invalid_forecast_propagates(change, checkpoint, monkeypatch, make_contexts):
    torch = pytest.importorskip("torch")
    folder, hashes = checkpoint
    spec = replace(c.CONTEMPORARY["timesfm3"], **hashes)
    _, _, _, call = _native(monkeypatch, "timesfm3", torch)
    monkeypatch.setattr(c, "_verify_package", lambda spec: None)
    forecast, _ = spec.build(folder)
    series = make_contexts(1, 28)[0]
    result = np.zeros((96, 9), dtype=np.float32)
    if change == "short":
        series = series.iloc[1:]
    if change == "gap":
        series.index = series.index[:-1].append(pd.DatetimeIndex([series.index[-1] + pd.Timedelta("15min")]))
    if change == "nan":
        series.iloc[7] = np.nan
    if change == "input_bound":
        series.iloc[7] = -1e20
    if change == "output_bound":
        result[3, 5] = 1e20
    if change == "shape":
        result = result.T
    if change == "inf":
        result[-1, -1] = np.inf
    if change == "error":
        call.side_effect = RuntimeError("native failure")
    call.return_value = SimpleNamespace(quantiles=result)
    with pytest.raises(RuntimeError if change == "error" else ValueError):
        forecast([series], 95 if change == "horizon" else 96, QUANTILE_LEVELS[::-1] if change == "levels"
                 else QUANTILE_LEVELS, int(change == "seed"))
    assert call.call_count == int(change in ("shape", "inf", "error", "output_bound"))


# Loading the exploratory registry must leave automatic primary comparisons alone.
def test_exploratory_models_stay_out_of_default_families():
    from benchmark.report import default_families
    assert set(c.CONTEMPORARY) == set(NAMES)
    assert set(ZERO_SHOT) == {"chronos2", "chronos_bolt_base", "timesfm25", "tirex", "toto", "moirai2_small"}
    available = set(ZERO_SHOT) | set(NAMES) | {"ag_snaive96"}
    tests = default_families(available, ("ag_snaive96", 28), {m: b.contexts for m, b in ZERO_SHOT.items()}, {})
    assert tests and not any({test.model, test.against} & set(NAMES) for test in tests)
