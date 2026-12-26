# Tests for the LLMTime harness forecaster (benchmark/models/llmtime_models.py) with a mocked completion function
# (no model load):
# - point-only output (every quantile is the median)
# - a visible "fallback" when every sample is filtered
# - no clipping of negative forecasts
# - one origin failing does not fail the others
# - the seed is set before every origin
# - filter counts are drained per call
# - the registry entry
# - on a CUDA GPU: one model copy whatever the free memory, in the adapter and in the cluster gate
# - the evidence the gate keeps when a repeat differs
# Needs torch (the bench venv).

import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from benchmark.models import LLMTIME, MISTRAL_7B  # noqa: E402
from benchmark.models.llmtime_models import llmtime_forecaster  # noqa: E402
from benchmark.tasks import HORIZON, QUANTILE_LEVELS, context_window  # noqa: E402
from src.models.serialize import create_scaler  # noqa: E402

STEPS = np.arange(HORIZON)
WAVE = 500 + np.round(300 * np.sin(STEPS / 5)).astype(int)
LOW = -1500 + np.round(300 * np.sin(STEPS / 5)).astype(int)  # maps below 0 for a context starting at 0


# Serializes integers like the local LLMTime settings.
def _text(values) -> str:
    return ",".join(str(int(v)) for v in values)


# A 14-day context with a daily cycle between `low` and `low` + 20, ending at `end`.
def _context(low: float = 0.0, end: str = "2026-02-15") -> pd.Series:
    index = pd.date_range(end=pd.Timestamp(end) - pd.Timedelta("15min"), periods=1344, freq="15min")
    return pd.Series(low + 10 + 10 * np.sin(np.arange(1344) * 2 * np.pi / 96), index=index)


# A completion function giving the n-th answer on its n-th call (one call per origin): "fail" raises, "flat" gives
# only filtered samples, "low" puts a sample far below the context, anything else the wave. Records the torch seed seen.
def _complete(answers: list, seeds: list):
    calls = iter(answers)

    def complete(prompt, settings, num_forecasts, **_):
        import torch
        seeds.append(torch.initial_seed())
        answer = next(calls)
        if answer == "fail":
            raise RuntimeError("MPS out of memory")
        if answer == "flat":
            return [_text([500] * HORIZON)] * num_forecasts
        return [_text(WAVE), _text(WAVE + 10), _text(LOW if answer == "low" else WAVE + 20)][:num_forecasts]
    return complete


def test_point_only_fallback_failure_and_counts():
    contexts = [_context(), _context(low=5.0), _context(low=-3.0)]
    seeds = []
    forecast, params = llmtime_forecaster(*MISTRAL_7B, num_forecasts=3,
                                          complete=_complete(["wave", "flat", "fail"], seeds))

    out, status = forecast(contexts, HORIZON, QUANTILE_LEVELS, 7)

    assert status == ["ok", "fallback", "failed"] and out.shape == (3, HORIZON, len(QUANTILE_LEVELS))
    assert np.ptp(out[:2], axis=-1).max() == 0  # point-only: every quantile is the median
    scaler = create_scaler(contexts[0].to_numpy(), 0.95, 0.3)
    np.testing.assert_allclose(out[0, :, 0], scaler.inverse_transform((WAVE + 10) / 1000))
    np.testing.assert_array_equal(out[1, :, 4], np.full(HORIZON, contexts[1].iloc[-1]))
    assert np.isnan(out[2]).all() and seeds == [7, 7, 7]
    assert forecast.drain_diagnostics() == {"completions": 6, "parse_failed": 0, "filtered_a": 0, "filtered_b": 3,
                                            "filtered_c": 0, "filtered_d": 0, "valid": 3, "parsed_clean": 6,
                                            "split": 0, "repeated": 0, "truncated": 0, "other_repair": 0, "repaired": 0,
                                            "generation_failures": 1, "no_survivors": 1, "fallback_origins": 1}
    assert forecast.drain_diagnostics() == {}
    assert params["point_only"] and params["clipping"] is None and params["batch_size"] == 1
    assert (params["model_id"], params["revision"]) == MISTRAL_7B and params["dtype"] == "float16"
    assert params["multi_gpu"] is False and params["device_backend"] is None  # mocked: no device used


def test_negative_forecasts_are_not_clipped_and_an_origin_does_not_depend_on_its_batch():
    context = _context()
    low, _ = llmtime_forecaster(*MISTRAL_7B, num_forecasts=3, complete=_complete(["low"], []))[0](
        [context], HORIZON, QUANTILE_LEVELS, 0)
    assert low.min() < 0  # the median of WAVE, WAVE + 10 and LOW, mapped back without clipping at 0

    alone, _ = llmtime_forecaster(*MISTRAL_7B, complete=_complete(["wave"], []))[0](
        [context], HORIZON, QUANTILE_LEVELS, 0)
    batch, _ = llmtime_forecaster(*MISTRAL_7B, complete=_complete(["flat", "wave"], []))[0](
        [_context(low=5.0), context], HORIZON, QUANTILE_LEVELS, 0)
    np.testing.assert_array_equal(alone[0], batch[1])


def test_registered_llmtime_runs_on_14_days_with_the_pinned_mistral():
    baseline = LLMTIME["llmtime_mistral7b"]
    assert baseline.contexts == (14,)
    assert baseline.weights == (*MISTRAL_7B, "model-00001-of-00002.safetensors")


# Local generation: one device, one sample at a time, at the pinned revision; no GPU backend fails the build.
def test_local_generation_is_single_device_and_needs_a_gpu(monkeypatch):
    from src.models import local_llm
    from src.models.serialize import get_serializer_settings
    calls = []
    monkeypatch.setattr(local_llm, "get_device_backend", lambda: "mps")
    monkeypatch.setattr(local_llm, "local_llm_completion", lambda **kwargs: calls.append(kwargs) or [_text(WAVE)])
    forecast, params = llmtime_forecaster(*MISTRAL_7B, num_forecasts=1)
    forecast([_context()], HORIZON, QUANTILE_LEVELS, 0)
    assert params["device_backend"] == "mps"
    assert {k: calls[0][k] for k in ("model_name", "revision", "dtype", "batch_size", "multi_gpu")} == {
        "model_name": MISTRAL_7B[0], "revision": MISTRAL_7B[1], "dtype": "float16", "batch_size": 1, "multi_gpu": False}
    assert calls[0]["settings"] == get_serializer_settings(model_name=MISTRAL_7B[0], provider="local", is_local=True)

    monkeypatch.setattr(local_llm, "get_device_backend", lambda: "cpu")
    with pytest.raises(RuntimeError, match="NEEDS A GPU"):
        llmtime_forecaster(*MISTRAL_7B)



# Fail before generation, then repair a sample on the next sensor. Counters start fresh after draining.
def test_generation_failures_exclude_input_errors_and_diagnostics_reset(monkeypatch):
    from src.models import nvp_llms
    forecast, _ = llmtime_forecaster(*MISTRAL_7B, num_forecasts=1, complete=lambda **kw: ["123145167189"])
    with monkeypatch.context() as m:
        m.setattr(nvp_llms, "build_forecast_prompt", lambda **kw: 1 / 0)
        _, status = forecast([_context()], HORIZON, QUANTILE_LEVELS, 0)
    assert status == ["failed"] and forecast.drain_diagnostics()["generation_failures"] == 0
    _, status = forecast([_context()], HORIZON, QUANTILE_LEVELS, 0)
    counts = forecast.drain_diagnostics()
    assert status == ["ok"] and counts["generation_failures"] == counts["no_survivors"] == counts["fallback_origins"] == 0
    assert counts["valid"] == counts["split"] == counts["repeated"] == counts["repaired"] == 1
    assert not forecast.drain_diagnostics()


# Token IDs with the tensor calls the generation path makes.
class _Ids(np.ndarray):
    def to(self, device):
        return self


# One fake A100. Only the weights, the tokenizer and the free-memory reading are replaced, so the model cache and the
# device choice of src/models/local_llm.py run for real. Every loaded copy takes 13.5 GiB.
@pytest.fixture
def gpu(monkeypatch):
    import torch
    import transformers
    from src.models import local_llm
    state = SimpleNamespace(free=39.0, loads=[], answers=lambda: _text(WAVE))

    class Tokenizer:
        pad_token, pad_token_id = "x", 0

        def __call__(self, texts, **_):
            return {"input_ids": np.ones((len(texts), 10), dtype=int).view(_Ids)}

        def encode(self, text, **_):
            return [1] * 10

        def batch_decode(self, ids, **_):
            return [state.answers() for _ in ids]

    def load(model_id, device_map, **_):
        state.loads.append(device_map)
        state.free -= 13.5
        weights = SimpleNamespace(dtype=torch.float16, device=torch.device("cuda"))
        return SimpleNamespace(training=False, eval=lambda: None, parameters=lambda: iter([weights]),
                               generate=lambda **kw: np.ones((len(kw["input_ids"]), 15), dtype=int).view(_Ids))

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_, **__: Tokenizer())
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load)
    monkeypatch.setattr(local_llm, "_model_cache", {})
    monkeypatch.setattr(local_llm, "get_bad_words_ids", lambda *_: [])
    for name, value in {"is_available": True, "device_count": 1, "synchronize": None, "reset_peak_memory_stats": None,
                        "max_memory_allocated": 0}.items():
        monkeypatch.setattr(torch.cuda, name, lambda *_, value=value: value)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: (int(state.free * 1024 ** 3), 40 * 1024 ** 3))
    return state


# Another process takes memory between two origins: the loaded copy keeps generating, no second one is loaded.
def test_falling_free_memory_does_not_load_a_second_model(gpu):
    forecast, params = LLMTIME["llmtime_mistral7b"].build()
    for taken in (11, 0):
        _, status = forecast([_context()], HORIZON, QUANTILE_LEVELS, 0)
        assert status == ["ok"]
        gpu.free -= taken
    assert gpu.free < 15 and gpu.loads == ["cuda:0"]
    assert params["device"] == "cuda:0"


# The gate half of the cluster job (after its identity checks) on the fake GPU. A repeat that differs keeps both
# measurements and the ones before it in the log, and writes no receipt.
@pytest.mark.parametrize("differs", [False, True])
def test_the_gate_measures_the_generating_model_and_keeps_failed_evidence(gpu, monkeypatch, tmp_path, capsys, differs):
    import torch
    from src.models.local_llm import load_local_model
    project = Path(__file__).resolve().parents[2]
    script = (project / "hpc_setup/jobs/llmtime.sh").read_text().split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    gate = script[script.index("# W' and a fixture smoke check."):]
    monkeypatch.chdir(project)
    samples = []

    # Smoke, W twice, V twice, five samples each. The last measurement is the repeat of V.
    def answer():
        samples.append(1)
        return _text(WAVE + (50 if differs and len(samples) > 20 else 0))

    gpu.answers = answer
    origin = pd.Timestamp("2026-02-15")
    receipt = tmp_path / "receipt.json"
    scope = dict(torch=torch, json=json, hashlib=hashlib, time=time, LLMTIME=LLMTIME, HORIZON=HORIZON,
                 QUANTILE_LEVELS=QUANTILE_LEVELS, context_window=context_window, load_local_model=load_local_model,
                 model_id=MISTRAL_7B[0], revision=MISTRAL_7B[1], identity={"commit": "a" * 40}, receipt=receipt,
                 sha256_file=lambda path: "digest", series={"W": _context(), "V": _context(low=5.0)},
                 dates={"W": [origin] * 3, "V": [origin] * 3})
    if not differs:
        exec(compile(gate, "llmtime.sh", "exec"), scope)
        saved = json.loads(receipt.read_text())
        assert saved["passed"] and [len(m["repeat"]["tokens"]) for m in saved["measurements"].values()] == [5, 5]
    else:
        with pytest.raises(SystemExit, match="DETERMINISM FAILED FOR V"):
            exec(compile(gate, "llmtime.sh", "exec"), scope)
        kept = json.loads(capsys.readouterr().out)
        assert not receipt.exists() and kept["identity"] == scope["identity"] and set(kept["measurements"]) == {"W"}
        assert kept["failed"]["sensor"] == "V" and kept["fixture"]["status"] == "ok"
        assert kept["failed"]["first"]["forecast_sha256"] != kept["failed"]["repeat"]["forecast_sha256"]
    assert gpu.loads == ["cuda:0"] and len(samples) == 25
