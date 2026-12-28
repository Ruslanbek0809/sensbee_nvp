# Tests for the Qwen context forecaster (benchmark/models/context_models.py), with stub answers or a stub model:
# - the strict parser, the bounds filter, the median and the counted fallback
# - shape filters only count
# - the generation settings, the token mask up to the model's output width, and where an answer ends
# - one origin failing does not fail the others, and the seed is set before every origin
# - through the runner: each origin gets its own prompt, and no later value reaches it
# - the registry names form one selection family
# The integration test needs the tokenizer files in the local Hugging Face cache, never the weights.
# Needs torch (the bench venv).

import dataclasses
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from benchmark import context_prompts, runner  # noqa: E402
from benchmark.models import CONTEXT_LLM, QWEN3_14B  # noqa: E402
from benchmark.models import context_models as cm  # noqa: E402
from benchmark.report import validation_selection  # noqa: E402
from benchmark.snapshot import MANIFEST_NAME, write_raw_csv  # noqa: E402
from benchmark.tasks import HORIZON, QUANTILE_LEVELS, SensorTask  # noqa: E402

WEATHER, HALL = "STUTZERBACH_WEATHER_STATION", "EISHALLE"
MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
RAMP = [10 + 0.1 * i for i in range(HORIZON)]
WAVE = [10 + round(5 * np.sin(i / 5), 1) for i in range(HORIZON)]


def _text(values) -> str:
    return ",".join(f"{v:.1f}" for v in values)


# A 14-day context from 0 to 20 that ends on 7.
def _context() -> pd.Series:
    values = np.tile([0.0, 20.0], 672)
    values[-1] = 7.0
    return pd.Series(values, index=pd.date_range("2026-02-01", periods=1344, freq="15min"))


# Runs the forecaster on contexts with one list of (text, ended) answers per origin, or an exception to raise.
def _forecast(*answers, seeds=None):
    calls = iter(answers)

    def complete(messages):
        import torch
        if seeds is not None:
            seeds.append((torch.initial_seed(), torch.rand(1).item()))
        answer = next(calls)
        if isinstance(answer, Exception):
            raise answer
        return answer
    forecast, params = cm.context_forecaster(*QWEN3_14B, "D0", complete=complete)
    out, status = forecast([_context()] * len(answers), HORIZON, QUANTILE_LEVELS, 7,
                           covariates=[MESSAGES] * len(answers))
    return out, status, forecast.drain_diagnostics(), params


@pytest.mark.parametrize("text", [
    _text(WAVE[:-1]), _text(WAVE + [1.0]), _text(WAVE) + ",", "," + _text(WAVE), _text(WAVE).replace(",", ",,", 1),
    *(_text(WAVE[:-1]) + "," + bad for bad in ("1e3", "+1", ".5", "5.", "1.2.3", "--1", "- 1", "1 2", "٣", "nan", "",
                                               "1\n", "9" * 400)),
    _text(WAVE) + "\n", "\n" + _text(WAVE), _text(WAVE).replace(",", ";"), ""],
    ids=lambda text: f"{len(text)}-{text[-6:]!r}")
def test_the_parser_repairs_nothing(text):
    assert cm.parse_answer(text, HORIZON) is None


def test_the_parser_accepts_spaces_around_fields_and_plain_numbers():
    fields = ["-0", "007", "-12.50"] + ["3"] * (HORIZON - 3)
    np.testing.assert_array_equal(cm.parse_answer("  " + " , ".join(fields) + " ", HORIZON),
                                  [0.0, 7.0, -12.5] + [3.0] * (HORIZON - 3))


# The context spans 0 to 20, so the limits are -40 and 60, both allowed.
@pytest.mark.parametrize("value,accepted", [("-40", 1), ("60", 1), ("-40.1", 0), ("60.1", 0)])
def test_the_bounds_filter_rejects_the_whole_sample_just_outside(value, accepted):
    out, status, counts, _ = _forecast([(_text(WAVE[:-1]) + "," + value, True)])
    assert (counts["accepted"], counts["out_of_bounds"]) == (accepted, 1 - accepted)
    assert status == ["ok" if accepted else "fallback"]
    if not accepted:
        np.testing.assert_array_equal(out[0], np.full((HORIZON, len(QUANTILE_LEVELS)), 7.0))  # the last observed value


# A context that hardly varies still leaves 10 units of room on both sides.
def test_the_bounds_have_a_minimum_width():
    assert cm.bounds(np.array([5.0, 6.0])) == (-5.0, 16.0) and cm.bounds(np.array([0.0, 6.0])) == (-12.0, 18.0)


# Four usable samples (an even count) and three rejects. The median is the midpoint of the middle two.
def test_median_counts_and_unclipped_negative_values():
    flat = [(_text([v] * HORIZON), True) for v in (-9.0, -3.0, -2.0, 30.0)]
    out, status, counts, params = _forecast([*flat, (_text(WAVE), False), ("1,2", True), (_text([99.0] * 96), True)])
    assert status == ["ok"] and out.shape == (1, HORIZON, len(QUANTILE_LEVELS))
    np.testing.assert_array_equal(out, np.full(out.shape, -2.5))
    digest = counts.pop("prompts_sha256")
    assert len(digest) == 64
    assert counts == {"completions": 7, "unfinished": 1, "parse_failed": 1, "out_of_bounds": 1, "accepted": 4,
                      "shape_constant": 4, "shape_flat": 4, "shape_linear": 4, "shape_any": 4,
                      "generation_failures": 0, "fallback_origins": 0}
    assert params["point_only"] is True and params["arm"] == "D0"


# Shape rules are judged one by one: a ramp is linear only, 0/1 steps are two-valued only.
def test_shape_rules_are_counted_separately_and_reject_nothing():
    steps = [float(i % 3 == 0) for i in range(HORIZON)]
    _, status, counts, _ = _forecast([(_text(RAMP), True), (_text(steps), True), (_text(WAVE), True)])
    assert status == ["ok"] and counts["accepted"] == 3
    assert [counts[f"shape_{k}"] for k in ("constant", "flat", "linear", "any")] == [1, 0, 1, 2]


def test_a_failed_origin_leaves_the_others_and_every_origin_is_seeded():
    seeds, good = [], [(_text(WAVE), True)]
    out, status, counts, _ = _forecast(good, RuntimeError("CUDA out of memory"), good, seeds=seeds)
    assert status == ["ok", "failed", "ok"] and np.isnan(out[1]).all()
    assert seeds[0][0] == 7 and seeds == [seeds[0]] * 3  # the same seed and the same first draw for every origin
    np.testing.assert_allclose(out[2][:, 0], WAVE)
    assert counts["generation_failures"] == 1 and counts["fallback_origins"] == 0


# An error between two origins makes the runner forecast both again, one by one. The abandoned call leaves no counts.
def test_a_retried_batch_is_counted_once(monkeypatch):
    calls, real = [], cm.bounds

    def flaky(context):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("transient")
        return real(context)
    monkeypatch.setattr(cm, "bounds", flaky)
    forecast, _ = cm.context_forecaster(*QWEN3_14B, "D0", complete=lambda messages: [(_text(WAVE), True)] * 10)
    _, status = runner._predict(forecast, [_context()] * 2, QUANTILE_LEVELS, 0, [MESSAGES] * 2)
    counts = forecast.drain_diagnostics()
    assert status == ["ok", "ok"] and (counts["completions"], counts["accepted"]) == (20, 20)
    prompts = json.dumps([MESSAGES] * 2, ensure_ascii=False).encode()
    assert counts["prompts_sha256"] == hashlib.sha256(prompts).hexdigest()


# A tokenizer of 20 ids over a model with 24 outputs: 0-9 digits, then "-", ".", ",", " ", " -", "a", "1a", "\n" and
# the two end tokens. generate() returns prompt + answer, as transformers does.
PIECES = [*"0123456789", "-", ".", ",", " ", " -", "a", "1a", "\n", "<|im_end|>", "<|endoftext|>"]


class _Tokenizer:
    def __len__(self):
        return len(PIECES)

    def decode(self, ids, skip_special_tokens=False):
        return "".join(PIECES[int(i)] for i in ids if not (skip_special_tokens and int(i) >= 18))

    def apply_chat_template(self, messages, **kwargs):
        import torch
        self.messages, self.kwargs = messages, kwargs
        return SimpleNamespace(to=lambda device: {"input_ids": torch.ones((1, 5), dtype=torch.long),
                                                  "attention_mask": torch.ones((1, 5), dtype=torch.long)})


@pytest.fixture
def chat(monkeypatch):
    import torch
    from src.models import local_llm
    monkeypatch.setattr(cm, "END_TOKENS", (18, 19))
    monkeypatch.setattr(cm, "PAD_TOKEN", 19)
    state = SimpleNamespace(tokenizer=_Tokenizer(), loads=[], calls=[], backend="cuda",
                            answers=[[1, 12, 14, 2, 18, 19], [3, 19, 19, 19, 19, 19], [4, 4, 4, 4, 4, 4]])

    def generate(**kwargs):
        state.calls.append(kwargs)
        return torch.cat([torch.ones((len(state.answers), 5), dtype=torch.long), torch.tensor(state.answers)], dim=1)

    def load(*args, **kwargs):
        state.loads.append((args, kwargs))
        model = SimpleNamespace(generate=generate, device="cuda:0", config=SimpleNamespace(vocab_size=24))
        return model, state.tokenizer

    monkeypatch.setattr(local_llm, "load_local_model", load)
    monkeypatch.setattr(local_llm, "get_device_backend", lambda: state.backend)
    return state


# What reaches transformers: the locked sampling settings, thinking off, and every id blocked that is not made of
# digits, minus, point, comma and space, also the four outputs the tokenizer doesn't know.
def test_generation_settings_token_mask_and_answer_ends(chat):
    forecast, params = CONTEXT_LLM["qwen3_d0"].build()
    _, status = forecast([_context()], HORIZON, QUANTILE_LEVELS, 0, covariates=[MESSAGES])
    counts = forecast.drain_diagnostics()
    assert status == ["fallback"] and (counts["unfinished"], counts["parse_failed"]) == (2, 4)  # two batches
    assert chat.loads == [((QWEN3_14B[0],), {"device": "cuda:0", "dtype": "bfloat16", "revision": QWEN3_14B[1]})]
    assert chat.tokenizer.messages == MESSAGES
    assert chat.tokenizer.kwargs["enable_thinking"] is False and chat.tokenizer.kwargs["add_generation_prompt"] is True
    assert not chat.tokenizer.kwargs.get("truncation")
    calls = [{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")} for c in chat.calls]
    assert len(calls) == 2 and calls[0] == calls[1]
    call = calls[0]
    assert sorted(call.pop("suppress_tokens")) == [15, 16, 17, 20, 21, 22, 23]
    assert call == {"do_sample": True, "num_return_sequences": 5, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                    "min_p": 0.0, "repetition_penalty": 1.0, "num_beams": 1, "max_new_tokens": 1024,
                    "eos_token_id": [18, 19], "pad_token_id": 19}
    assert (params["num_samples"], params["samples_per_batch"]) == (10, 5) and params["revision"] == QWEN3_14B[1]


def test_an_answer_is_cut_at_its_first_end_token_and_keeps_anything_unexpected(chat):
    chat.answers.append([5, 17, 6, 18, 19, 19])
    from src.models import local_llm
    model, tokenizer = local_llm.load_local_model(QWEN3_14B[0])
    assert cm.chat_answers(model, tokenizer, MESSAGES, []) == 2 * [
        ("1, -2", True), ("3", True), ("444444", False), ("5\n6", True)]


# The real transformers generate() on a tiny random Qwen3 (24 outputs, no pretrained weights): it takes the settings,
# never writes a blocked character, and repeats itself with the same seed. The second batch draws new answers.
def test_real_generation_keeps_to_the_allowed_characters(chat, monkeypatch):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    monkeypatch.setattr(cm, "MAX_NEW_TOKENS", 40)
    torch.manual_seed(1)
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=24, hidden_size=16, intermediate_size=16, num_hidden_layers=1,
                                         num_attention_heads=2, num_key_value_heads=1, head_dim=8)).eval()
    allowed = cm.allowed_token_ids(chat.tokenizer) | set(cm.END_TOKENS)
    runs = []
    for _ in range(2):
        torch.manual_seed(0)
        runs.append(cm.chat_answers(model, chat.tokenizer, MESSAGES, [i for i in range(24) if i not in allowed]))
    assert runs[0] == runs[1] and len(runs[0]) == 10 and runs[0][:5] != runs[0][5:]
    assert set("".join(text for text, _ in runs[0])) <= set("0123456789-., ")


# The pinned tokenizer and generation settings, from the local cache only.
@pytest.mark.integration
@pytest.mark.parametrize("arm", context_prompts.ARMS)
def test_the_pinned_tokenizer_renders_and_decodes_the_prompt(arm):
    from huggingface_hub import try_to_load_from_cache
    from transformers import AutoTokenizer, GenerationConfig
    model, revision = QWEN3_14B
    if not isinstance(try_to_load_from_cache(model, "tokenizer.json", revision=revision), str):
        pytest.skip("the Qwen tokenizer is not in the local Hugging Face cache")
    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, local_files_only=True)
    settings = GenerationConfig.from_pretrained(model, revision=revision, local_files_only=True)
    assert tuple(settings.eos_token_id) == cm.END_TOKENS and settings.pad_token_id == cm.PAD_TOKEN
    assert tokenizer.convert_ids_to_tokens(list(cm.END_TOKENS)) == ["<|im_end|>", "<|endoftext|>"]
    index = pd.date_range("2026-01-01", "2026-02-16", freq="15min", inclusive="left")
    series = pd.Series(np.sin(np.arange(len(index)) / 9) * 12, index=index)
    system, user = context_prompts.build_messages(arm, WEATHER, pd.Timestamp("2026-02-16"), series, {
        name: series for name in context_prompts.NEIGHBOURS[WEATHER]})
    ids = tokenizer.apply_chat_template([system, user], add_generation_prompt=True, enable_thinking=False)["input_ids"]
    assert tokenizer.decode(ids) == (f"<|im_start|>system\n{system['content']}<|im_end|>\n<|im_start|>user\n"
                                     f"{user['content']}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert len(ids) + cm.MAX_NEW_TOKENS <= 32768  # the native context length (model card)
    allowed = cm.allowed_token_ids(tokenizer)
    answer = "-0.5, 12.0,7"
    assert set(tokenizer.encode(answer)) <= allowed and not set(cm.END_TOKENS) & allowed
    assert all(set(tokenizer.decode([i])) <= set("0123456789-., ") for i in allowed)


@pytest.mark.parametrize("backend", ["cpu", "mps"])
def test_building_without_a_cuda_gpu_fails(chat, backend):
    chat.backend = backend
    with pytest.raises(RuntimeError, match="NEEDS A CUDA GPU"):
        CONTEXT_LLM["qwen3_tuned_d2"].build()


# A snapshot of both target sensors and the two neighbours, with a value change from `changed_from` on.
def _snapshot(folder, changed_from=None):
    times = pd.date_range("2026-01-01", "2026-02-20", freq="15min", inclusive="left")
    rng, sensors = np.random.default_rng(3), {}
    for name in (WEATHER, "MANEBACH_WEATHER_STATION", "FRAUENWALD_WEATHER_STATION", HALL):
        column = "visitors_total" if name == HALL else "temperature"
        values = rng.integers(0, 40, len(times)).astype(float)
        if changed_from is not None:
            values[times >= changed_from] += 500
        digest = write_raw_csv(pd.DataFrame({"created_at": times, column: values}), folder / f"raw/{name}.csv.gz")
        sensors[name] = {"file": f"raw/{name}.csv.gz", "sha256": digest}
    (folder / MANIFEST_NAME).write_text(json.dumps({"snapshot_id": "test", "sensors": sensors}))
    return folder


TASKS = {WEATHER: SensorTask("temperature", "AVG", "regular", "2026-02-10", "2026-02-12"),
         HALL: SensorTask("visitors_total", "MAX", "visitors", "2026-02-10", "2026-02-12")}


# One run per arm through runner.run. Returns the messages each origin was given, in order.
def _run(tmp_path, arm: str, snapshot, name: str):
    seen = []
    forecast, params = cm.context_forecaster(*QWEN3_14B, arm,
                                             complete=lambda m: seen.append(m) or [(_text(WAVE), True)])
    folder = runner.run(forecast, name, snapshot, tmp_path / "runs", tasks=TASKS, context_days=(14,), run_id=name,
                        model_params=params)
    return seen, json.loads((folder / "run.json").read_text())


# The harness hands every origin its own prompt. Raising everything from the first origin on changes only the prompts
# of later origins.
@pytest.mark.parametrize("arm", context_prompts.ARMS)
def test_the_runner_gives_each_origin_its_own_past_only_prompt(tmp_path, arm):
    first = pd.Timestamp("2026-02-10")
    seen, record = _run(tmp_path, arm, _snapshot(tmp_path / "a"), "one")
    later, _ = _run(tmp_path, arm, _snapshot(tmp_path / "b", changed_from=first), "two")
    assert len(seen) == 10 and record["model_params"]["arm"] == arm and record["context_days"] == [14]
    labels = [m[1]["content"].split("History\n")[1][:16] for m in seen]
    assert labels[:2] == ["2026-01-27 Tuesd", "2026-01-27 Tuesd"] and len({m[1]["content"] for m in seen}) == 10
    same = [a == b for a, b in zip(seen, later)]
    assert same == ([True] + [False] * 4) * 2
    digests = [record["counts"][s]["diagnostics"]["prompts_sha256"] for s in TASKS]
    assert digests == [hashlib.sha256(json.dumps(part, ensure_ascii=False).encode()).hexdigest()
                       for part in (seen[:5], seen[5:])]


# Refused before the first answer, so no expensive forecast is lost: another context length, covariates, and a sensor
# without a prompt behind one that has it.
@pytest.mark.parametrize("options", [{"context_days": (28,)}, {"covariates": "sun"},
                                     {"tasks": {WEATHER: TASKS[WEATHER], "MANEBACH_WEATHER_STATION": TASKS[WEATHER]}}],
                         ids=lambda options: next(iter(options)))
def test_the_runner_refuses_what_has_no_prompt(tmp_path, options):
    seen = []
    forecast, _ = cm.context_forecaster(*QWEN3_14B, "D2", complete=lambda m: seen.append(m) or [])
    with pytest.raises(ValueError, match="PROMPT ARM"):
        runner.run(forecast, "x", _snapshot(tmp_path / "s"), tmp_path / "runs",
                   **{"tasks": {WEATHER: TASKS[WEATHER]}, "context_days": (14,), **options})
    assert not seen


# Widening would drop the prompt, and repeated point deciles have no band to widen.
def test_the_harness_refuses_band_widening_before_building_the_model(monkeypatch, capsys):
    from scripts import run_harness
    monkeypatch.setitem(run_harness.CONTEXT_LLM, "qwen3_d0", None)  # building it would raise another error
    monkeypatch.setattr("sys.argv", ["run_harness", "--snapshot", ".", "--out", ".", "--model", "qwen3_d0", "--sensors",
                                     HALL, "--band-factor", "1.2"])
    with pytest.raises(SystemExit):
        run_harness.main()
    assert "--band-factor" in capsys.readouterr().err.splitlines()[-1]


# D1 and D2 compete for one pick per sensor, D1 wins an exact tie, and Qwen is no LLMTime model (which would add F4).
def test_the_context_arms_are_one_selection_family(tmp_path, monkeypatch):
    from benchmark.models import LLMTIME
    monkeypatch.setattr(runner, "git_state", lambda: {"repo": "sensbee_nvp", "commit": "a" * 40, "dirty": False})
    assert set(CONTEXT_LLM) == {"qwen3_d0", "qwen3_tuned_d1", "qwen3_tuned_d2"} and not set(CONTEXT_LLM) & set(LLMTIME)
    snapshot, runs = _snapshot(tmp_path / "s"), []
    tasks = {name: dataclasses.replace(task, test_start="2026-02-20", test_end="2026-03-20")
             for name, task in TASKS.items()}
    # One constant per sensor, in task order: D2 is better on the weather station, both are equal on the hall.
    for name, constants in (("qwen3_tuned_d2", iter([20.0, 20.0])), ("qwen3_tuned_d1", iter([100.0, 20.0]))):
        def forecast(contexts, horizon, levels, seed, constants=constants):
            return np.full((len(contexts), horizon, len(levels)), next(constants)), ["ok"] * len(contexts)
        runs.append(runner.run(forecast, name, snapshot, tmp_path / "runs", tasks=tasks, period="validation",
                               context_days=(14,), run_id=name))
    table = validation_selection(runs, context="14d")
    picked = table[table["selected"]].set_index("sensor")["model"].to_dict()
    assert set(table["family"]) == {"qwen3"} and picked == {WEATHER: "qwen3_tuned_d2", HALL: "qwen3_tuned_d1"}
