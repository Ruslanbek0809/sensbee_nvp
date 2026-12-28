# Qwen3-14B as a zero-shot chat forecaster for the LLM context arm (contract: benchmark/runner.py header). The prompts
# come from benchmark/context_prompts.py: the runner builds one per origin for a forecaster with a prompt_arm and passes
# it in place of a covariate window.
#
# Each origin gets ten sampled answers in two batches of five, after one torch.manual_seed(seed): ten copies of the
# longest prompt don't fit next to the weights on a 40 GB GPU. An answer counts only when
# - it ends with an end token within the token limit;
# - it is exactly one line of `horizon` plain numbers (nothing is split, repeated, cut or repaired);
# - every value lies inside the context's range plus twice that range (at least 10 units) on both sides.
# The forecast is the median of these answers, neither clipped nor rounded. Without any, it is the last observed value
# with status "fallback". An origin whose generation raises is "failed" and the others go on.
# The shape rules of the LLMTime filter (src/models/nvp_llms.py: constant, flat, linear) are only counted here.
# Point-only: ten answers don't make honest deciles, so every quantile is the median.
#
# The generation settings are fixed by the locked design. The token mask acts on the logits before temperature, top-k
# and top-p (transformers applies suppress_tokens first), so the 20 best tokens are chosen among the allowed ones.

import hashlib
import json
import logging
import re
from collections import Counter
from typing import Callable, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

NUM_SAMPLES = 10
BATCH_SIZE = 5
MAX_NEW_TOKENS = 1024
END_TOKENS = (151645, 151643)  # <|im_end|> and <|endoftext|> of the pinned generation_config.json
PAD_TOKEN = 151643
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0, "num_beams": 1}
DTYPE = "bfloat16"
DEVICE = "cuda:0"
ALLOWED_TEXT = re.compile(r"[0-9\-., ]+")
NUMBER = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")


# The values of one answer, or None unless it is exactly `horizon` comma-separated plain finite numbers.
def parse_answer(text: str, horizon: int) -> Optional[np.ndarray]:
    fields = [field.strip(" ") for field in text.split(",")]
    if len(fields) != horizon or not all(NUMBER.fullmatch(field) for field in fields):
        return None
    values = np.array([float(field) for field in fields])
    return values if np.isfinite(values).all() else None


# The lowest and highest value a sample may hold, from the unrounded context.
def bounds(context: np.ndarray) -> tuple[float, float]:
    low, high = float(context.min()), float(context.max())
    room = max(2 * (high - low), 10.0)
    return low - room, high + room


# The LLMTime shape rules a sample would break, with their thresholds applied to the raw values.
def shape_rules(sample: np.ndarray) -> list[str]:
    broken = {"shape_constant": len(np.unique(np.round(sample, 3))) <= 2, "shape_flat": float(np.std(sample)) < 0.001,
              "shape_linear": bool(np.all(np.abs(np.diff(sample, 2)) < 0.005))}
    return [rule for rule, hit in broken.items() if hit]


# Every token id whose text consists only of digits, minus, point, comma and space.
def allowed_token_ids(tokenizer) -> set[int]:
    return {i for i in range(len(tokenizer)) if ALLOWED_TEXT.fullmatch(tokenizer.decode([i]))}


# Samples NUM_SAMPLES answers to one chat prompt, BATCH_SIZE at a time. The batches continue one random stream, so they
# differ. Returns (text, ended) per answer: the text before the first end token, with anything unexpected left in it for
# the parser to reject, and whether there was an end token.
# suppressed: the ids to block. It must cover the model's whole output width, which is larger than the tokenizer.
def chat_answers(model, tokenizer, messages: list[dict], suppressed: list[int]) -> list[tuple[str, bool]]:
    import torch
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                           return_tensors="pt", return_dict=True).to(model.device)
    answers = []
    for _ in range(NUM_SAMPLES // BATCH_SIZE):
        with torch.no_grad():
            output = model.generate(**inputs, do_sample=True, num_return_sequences=BATCH_SIZE, **SAMPLING,
                                    max_new_tokens=MAX_NEW_TOKENS, eos_token_id=list(END_TOKENS),
                                    pad_token_id=PAD_TOKEN, suppress_tokens=suppressed)
        for ids in output[:, inputs["input_ids"].shape[1]:].tolist():
            end = next((i for i, token in enumerate(ids) if token in END_TOKENS), None)
            answers.append((tokenizer.decode(ids[:end], skip_special_tokens=False), end is not None))
    return answers


# Builds the chat forecaster of one arm ("D0", "D1" or "D2") and returns it with the effective settings.
# complete: maps chat messages to (text, ended) answers. By default it is local generation with the pinned model,
# loaded at the first origin.
def context_forecaster(model_id: str, revision: str, arm: str, complete: Optional[Callable] = None):
    diagnostics: Counter = Counter()
    prompts: list[list[dict]] = []
    suppressed: list[int] = []
    if complete is None:
        from src.models.local_llm import get_device_backend
        if get_device_backend() != "cuda":
            raise RuntimeError("THE CONTEXT ARM NEEDS A CUDA GPU")

    # Local generation. The model is cached by load_local_model, the blocked ids here.
    def generate(messages: list[dict]) -> list[tuple[str, bool]]:
        from src.models.local_llm import load_local_model
        model, tokenizer = load_local_model(model_id, device=DEVICE, dtype=DTYPE, revision=revision)
        if not suppressed:
            allowed = allowed_token_ids(tokenizer) | set(END_TOKENS)
            suppressed.extend(i for i in range(model.config.vocab_size) if i not in allowed)
        return chat_answers(model, tokenizer, messages, suppressed)

    # The accepted samples of one origin. Every rejection is counted under its first reason.
    def accepted(answers: list[tuple[str, bool]], context: np.ndarray, horizon: int,
                 counts: Counter) -> list[np.ndarray]:
        low, high = bounds(context)
        samples = []
        for text, ended in answers:
            sample = parse_answer(text, horizon) if ended else None
            if not ended:
                counts["unfinished"] += 1
            elif sample is None:
                counts["parse_failed"] += 1
            elif sample.min() < low or sample.max() > high:
                counts["out_of_bounds"] += 1
            else:
                samples.append(sample)
                broken = shape_rules(sample)
                counts.update([*broken, *(["shape_any"] if broken else [])])
        counts.update(completions=len(answers), accepted=len(samples))
        return samples

    # covariates: the chat messages of each origin (context_prompts.build_messages).
    # The counts are added at the end, so a call that raises and is retried by the runner leaves none.
    def forecast(contexts: list[pd.Series], horizon: int, levels: tuple[float, ...], seed: int,
                 covariates: list[list[dict]]) -> tuple[np.ndarray, list[str]]:
        import torch
        out = np.full((len(contexts), horizon, len(levels)), np.nan)
        status = []
        counts = Counter(dict.fromkeys(("completions", "unfinished", "parse_failed", "out_of_bounds", "accepted",
                                        "shape_constant", "shape_flat", "shape_linear", "shape_any",
                                        "generation_failures", "fallback_origins"), 0))
        for i, (context, messages) in enumerate(zip(contexts, covariates, strict=True)):
            values = context.to_numpy(dtype=float)
            torch.manual_seed(seed)
            try:
                answers = (complete or generate)(messages)
            except Exception as exc:
                logger.warning(f"CONTEXT ARM {arm} ORIGIN {i} FAILED ({type(exc).__name__}: {exc})")
                counts["generation_failures"] += 1
                status.append("failed")
                continue
            samples = accepted(answers, values, horizon, counts)
            if samples:
                point = np.median(np.stack(samples), axis=0)
            else:
                point = np.full(horizon, values[-1])
                counts["fallback_origins"] += 1
            status.append("ok" if samples else "fallback")
            out[i] = np.repeat(point[:, None], len(levels), axis=1)
        diagnostics.update(counts)
        prompts.extend(covariates)
        return out, status

    # Returns the counts and the SHA-256 of the prompts (as JSON, in origin order) since the last call and resets them.
    def drain_diagnostics() -> dict:
        digest = hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest()
        counts = {**diagnostics, "prompts_sha256": digest}
        diagnostics.clear()
        prompts.clear()
        return counts

    forecast.prompt_arm = arm
    forecast.drain_diagnostics = drain_diagnostics
    return forecast, {"library": "transformers", "method": "chat prompt (benchmark/context_prompts.py)", "arm": arm,
                      "model_id": model_id, "revision": revision, "dtype": DTYPE, "device": DEVICE,
                      "num_samples": NUM_SAMPLES, "samples_per_batch": BATCH_SIZE, **SAMPLING,
                      "max_new_tokens": MAX_NEW_TOKENS, "end_tokens": list(END_TOKENS), "enable_thinking": False,
                      "aggregation": "median", "clipping": None, "fallback": "last value, status fallback",
                      "point_only": True}
