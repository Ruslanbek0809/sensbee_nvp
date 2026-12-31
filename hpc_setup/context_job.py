# Offline October Qwen gates and single-job dispatch. Entry point: jobs/llm_context.sh.
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time
from unittest.mock import patch
import uuid

import numpy as np

from benchmark import context_prompts as prompts
from benchmark.models import CONTEXT_LLM, QWEN3_14B, library_versions
from benchmark.models import context_models as chat
from benchmark.snapshot import TIME_FORMAT, bucket_15min, git_state, load_snapshot, sha256_file
from benchmark.tasks import HORIZON, QUANTILE_LEVELS, STEP, TASKS, context_window, origin_table, target_series
from hpc_setup.qwen_checkpoint import FILES, verify_checkpoint

MANIFEST = "9e091e7b88ba2ed3891437b7edbdf7f7e0b29c4e5529f98bbdd93376a26a9366"
STATION, HALL = "STUTZERBACH_WEATHER_STATION", "EISHALLE"
SENSORS = [STATION, HALL]
CANDIDATES = ("qwen3_tuned_d1", "qwen3_tuned_d2")
STRIDE = {"validation": 5, "test": 1}
SIZES = {"validation": {STATION: 101, HALL: 109}, "test": {STATION: 213, HALL: 221}}
# First maximum per sensor in the frozen October D2 token inventory, no scores.
LONGEST = {STATION: ("validation", 37, 8175), HALL: ("test", 100, 4267)}


# Keep checks active under optimized Python.
def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


# Read the live allocation, not just the requested resources. Ignore LSF continuation wrapping.
def allocation(job: str, host: str, index: str) -> None:
    bjobs = shutil.which("bjobs") or str(Path(os.environ["LSF_BINDIR"]) / "bjobs")
    live = subprocess.check_output([bjobs, "-l", job], text=True, timeout=12)
    text = re.sub(r"\s+", "", live)
    expected = "num=1:mode=exclusive_process:mps=no:j_exclusive=yes:gmem=39936.00"
    resources, _, modes = text.partition("GPUREQUIREMENTDETAILS:")
    combined, _, effective = resources.partition("RESOURCEREQUIREMENTDETAILS:")[2].partition("Effective:")
    require(re.findall(r"Job<([0-9]+)>", text) == [job] and "Status<RUN>,Queue<BatchGPU>" in text
            and f"Allocated6Slot(s)onHost(s)<6*{host}>" in text and f"{host}:gpus={index};" in text
            and text.count(":gpus=") == 1
            and all("ngpus_physical=1.00:gmem=39936.00" in part and "span[hosts=1]" in part
                    for part in (combined, effective))
            and modes == f"Combined:{expected}Effective:{expected}",
            "UNVERIFIED LSF GPU ALLOCATION")


# Query only the UUID of logical device zero. Never alter LSF's ordering or scan for another device.
def device(cuda) -> dict:
    require(cuda.is_available() and cuda.device_count() == 1, "EXPECTED ONE CUDA DEVICE")
    name = cuda.get_device_name(0)
    require("A100" in name.replace("-", " ").split() and cuda.is_bf16_supported(), "EXPECTED BF16 A100")
    ident = "GPU-" + str(uuid.UUID(bytes=bytes(cuda.get_device_properties(0).uuid.bytes)))
    row = subprocess.check_output(["/usr/bin/nvidia-smi", "-i", ident, "--query-gpu=index,uuid,driver_version",
                                   "--format=csv,noheader,nounits"], text=True, timeout=5)
    index, actual, driver = map(str.strip, row.strip().split(","))
    require(index.isdecimal() and actual.lower() == ident.lower()
            and os.environ["CUDA_VISIBLE_DEVICES"].lower() in (index, ident.lower()), "WRONG GPU MASK")
    host, job = platform.node().split(".")[0], os.environ["LSB_JOBID"]
    allocation(job, host, index)
    free, total = cuda.mem_get_info(0)
    print("WORKER", host, job, ident, index, "FREE MiB", free // 2**20)
    require(free >= 39000 * 2**20, "LESS THAN 39000 MiB FREE")
    return dict(name=name, driver=driver, total_bytes=total)


# Reconstruct the ordered validation subset and full test grid before any generation.
def calendars(series: dict) -> tuple[dict, dict]:
    selected, probes = {}, {}
    for period, stride in STRIDE.items():
        selected[period] = {}
        for sensor in SENSORS:
            grid = origin_table(series[sensor], TASKS[sensor], period, (14,))
            dates = list(grid.loc[grid.valid, "origin"])
            require(len(dates) == SIZES[period][sensor], "UNEXPECTED OCTOBER CALENDAR")
            selected[period][sensor] = [d.strftime(TIME_FORMAT) for d in dates[::stride]]
            source, position, _ = LONGEST[sensor]
            if source == period:
                probes[sensor] = dates[position]
    return selected, probes


# No end token means all output tokens count. Ignore padding after the first terminator.
def lengths(rows: list) -> list[int]:
    return [next((i + 1 for i, t in enumerate(row) if t in chat.END_TOKENS), len(row)) for row in rows]


# Measure the real forecaster without changing its random stream or decoding. Hash raw answer IDs in order.
def measure(model, predict, cuda, context, messages: list, expected: int | None = None) -> tuple[dict, dict]:
    generate = model.generate
    tokens, outputs = [], []
    digest = hashlib.sha256()
    capacity = None

    # Retain generation inputs only for an independent worst-case memory probe if both batches end early.
    def observed(**kwargs):
        nonlocal capacity
        width = kwargs["input_ids"].shape[1]
        answer = generate(**kwargs)
        rows = answer[:, width:].tolist()
        require(len(rows) == chat.BATCH_SIZE and 0 < len(rows[0]) <= chat.MAX_NEW_TOKENS, "SHORT BATCH")
        tokens.append(width)
        outputs.extend(lengths(rows))
        digest.update(json.dumps(rows).encode())
        capacity = kwargs
        return answer

    cuda.synchronize()
    cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with patch.object(model, "generate", observed):
        values, status = predict([context], HORIZON, QUANTILE_LEVELS, 0, [messages])
    cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = cuda.max_memory_allocated()
    counts = predict.drain_diagnostics()
    result = dict(seconds=seconds, peak_bytes=peak, prompt_tokens=tokens, output_tokens=outputs,
                  answers_sha256=digest.hexdigest(), forecast_sha256=hashlib.sha256(values.tobytes()).hexdigest(),
                  status=status[0], counts=counts)
    # Keep the evidence in the job log. This check, a mismatch or the capacity probe can still stop the gates.
    print("MEASURED", json.dumps(result, allow_nan=False))
    require(status in (["ok"], ["fallback"]) and len(tokens) == 2 and tokens[0] == tokens[1]
            and (expected is None or tokens[0] == expected) and len(outputs) == counts["completions"] == 10
            and counts["generation_failures"] == 0 and np.isfinite(values).all()
            and sum(counts[k] for k in ("unfinished", "parse_failed", "out_of_bounds", "accepted")) == 10
            and counts["fallback_origins"] == int(status == ["fallback"]) == int(counts["accepted"] == 0),
            "INCOMPLETE OR INCONSISTENT QWEN GENERATION")
    return result, capacity


# Separate unscored load test. Never feed these forced-length samples to the parser, timers or selection.
def capacity_probe(model, cuda, inputs: dict) -> dict:
    import torch

    cuda.reset_peak_memory_stats()
    with torch.no_grad():
        output = model.generate(**inputs, min_new_tokens=chat.MAX_NEW_TOKENS)
    cuda.synchronize()
    width = inputs["input_ids"].shape[1]
    require(tuple(output.shape) == (chat.BATCH_SIZE, width + chat.MAX_NEW_TOKENS), "INCOMPLETE CAPACITY PROBE")
    return dict(samples=chat.BATCH_SIZE, width=chat.MAX_NEW_TOKENS, peak_bytes=cuda.max_memory_allocated())


# D compares everything except time and memory, even when both sets of answers give the same median.
def pair(model, predict, cuda, context, messages: list, expected: int) -> dict:
    first, inputs = measure(model, predict, cuda, context, messages, expected)
    repeat, _ = measure(model, predict, cuda, context, messages, expected)
    changed = sorted(k for k in first.keys() - {"seconds", "peak_bytes"} if first[k] != repeat[k])
    require(not changed, f"DETERMINISM FAILED: {changed}")
    capacity = None
    if max(first["output_tokens"]) < chat.MAX_NEW_TOKENS:
        capacity = capacity_probe(model, cuda, inputs)
    return dict(first=first, repeat=repeat, capacity=capacity)


# W checks the real model and tokenizer. Smoke first, then time one D2 origin per sensor and repeat it.
def gates(predict, cuda, frames: dict, series: dict, probes: dict) -> dict:
    import torch
    from src.data_access.data_loader import load_sensor_series_from_json
    from src.models.local_llm import load_local_model

    cuda.synchronize()
    start = time.perf_counter()
    model, tokenizer = load_local_model(QWEN3_14B[0], device=chat.DEVICE, dtype=chat.DTYPE, revision=QWEN3_14B[1])
    cuda.synchronize()
    cold = time.perf_counter() - start
    print("COLD SECONDS", cold)
    require(not model.training and all(p.dtype == torch.bfloat16 and str(p.device) == chat.DEVICE
                                       for p in model.parameters()), "EXPECTED CUDA BF16 EVALUATION")
    config = model.generation_config
    require(tuple(config.eos_token_id) == chat.END_TOKENS and config.pad_token_id == tokenizer.pad_token_id
            == chat.PAD_TOKEN and tokenizer.eos_token_id == chat.END_TOKENS[0]
            and len(tokenizer) == 151669 and model.config.vocab_size == 151936, "TOKENIZER OR MODEL DRIFT")
    fixture = load_sensor_series_from_json("data/temp_14day_sensbee_data.json", "temperature")
    origin = fixture.index[-1] + STEP
    messages = prompts.build_messages("D0", STATION, origin, fixture, {})
    smoke, _ = measure(model, predict, cuda, fixture.iloc[-1344:], messages)
    measurements = {}
    for sensor in SENSORS:
        date = probes[sensor]
        print("LONGEST PROMPT", sensor, date.strftime(TIME_FORMAT))
        neighbours = {n: bucket_15min(frames[n], "temperature", "AVG") for n in prompts.NEIGHBOURS[sensor]}
        messages = prompts.build_messages("D2", sensor, date, series[sensor], neighbours)
        result = pair(model, predict, cuda, context_window(series[sensor], date, 1344), messages, LONGEST[sensor][2])
        measurements[sensor] = dict(origin=date.strftime(TIME_FORMAT), **result)
        print("GATES T AND D PASSED", sensor, "CAPACITY", json.dumps(result["capacity"]))
    return dict(cold_seconds=cold, fixture=smoke, measurements=measurements)


# We count one cold load per process. Reject broken clocks and nonfinite JSON numbers.
def positive(value: float) -> float:
    require(type(value) in (float, int) and math.isfinite(value) and value > 0, "INVALID TIMING OR BUDGET")
    return value


# Only the first ordinary ten-answer forecast contributes to the projected job duration.
def hours(result: dict, dates: dict, sensors: list) -> float:
    seconds = positive(result["cold_seconds"])
    for sensor in sensors:
        seconds += len(dates[sensor]) * positive(result["measurements"][sensor]["first"]["seconds"])
    return seconds / 3600


# Two validation jobs. D0 and one or two selected-arm jobs on test, depending on the future picks.
def projections(result: dict, dates: dict) -> dict:
    validation = 2 * hours(result, dates["validation"], SENSORS)
    same = 2 * hours(result, dates["test"], SENSORS)
    test = dict(same_pick=same, different_picks=same + result["cold_seconds"] / 3600)
    return dict(validation=validation, october=test, january_same_workload_only=test)


# Never let receipts, approvals or new results enter the checkout, snapshot or model cache.
def external(path: Path, protected: tuple, new: bool) -> None:
    require(path.is_absolute() and path.resolve() == path and path.parent.is_dir()
            and not any(path.is_relative_to(root) for root in protected), "UNSAFE JOB PATH")
    require((not path.exists() and not path.is_symlink()) if new else path.is_file(), "UNEXPECTED JOB PATH STATE")


# Digest the bytes actually parsed, including the authorization's exact period, sensor list and budget.
def approved(path: Path, digest: str) -> dict:
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, "DIGEST MISMATCH")
    return json.loads(raw)


# One approved request = one harness invocation. Selection itself belongs to the later validation audit.
def dispatch(identity: dict, snapshot: Path, protected: tuple, receipt: Path, request: Path, digest: str) -> None:
    external(request, protected, new=False)
    plan = approved(request, digest)
    require(set(plan) == {"receipt_sha256", "period", "model", "sensors", "picks", "budget_hours", "output"},
            "INVALID JOB REQUEST")
    saved = approved(receipt, plan["receipt_sha256"])
    require(saved["identity"] == identity and saved["passed"] is True, "GATES DO NOT MATCH")
    period, model, sensors, picks = (plan[k] for k in ("period", "model", "sensors", "picks"))
    if period == "validation":
        require(model in CANDIDATES and sensors == SENSORS and picks == {}, "INVALID VALIDATION JOB")
    else:
        require(period == "test" and set(picks) == set(SENSORS) and all(picks[s] in CANDIDATES for s in SENSORS),
                "EXPECTED OCTOBER PICKS")
        expected = SENSORS if model == "qwen3_d0" else [s for s in SENSORS if picks[s] == model]
        require(expected and sensors == expected, "JOB DOES NOT MATCH PICKS")
    projected = hours(saved, identity["dates"][period], sensors)
    require(projected <= positive(plan["budget_hours"]), "PROJECTED HOURS EXCEED BUDGET")
    output = Path(plan["output"])
    external(output, protected, new=True)
    from scripts.run_harness import main as launch
    output.mkdir(mode=0o700)
    args = ["run_harness.py", "--snapshot", str(snapshot), "--out", str(output), "--model", model,
            "--contexts", "14", "--period", period, "--origin-stride", str(STRIDE[period]), "--seed", "0",
            "--sensors", *sensors]
    with patch.object(sys, "argv", args):
        launch()


# Use the same offline identity in both modes. Only a successful W/T/D sequence may create a receipt.
def main(mode: str, commit: str, source: str, filename: str, *extra: str) -> None:
    require((mode, len(extra)) in (("gates", 0), ("run", 2)) and re.fullmatch("[0-9a-f]{40}", commit),
            "INVALID QWEN JOB")
    home = Path(os.environ["HF_HOME"]).resolve()
    require(os.environ.get("HF_HUB_OFFLINE") == os.environ.get("TRANSFORMERS_OFFLINE") == "1"
            and Path(os.environ["TRANSFORMERS_CACHE"]).resolve() == home, "EXPECTED ONE OFFLINE CACHE")
    state = git_state()
    require(state.get("from") == "COMMIT file" and state["commit"] == commit and state["dirty"] is False,
            "UNEXPECTED DEPLOYMENT")
    snapshot, receipt = Path(source).resolve(), Path(filename)
    protected = (Path.cwd(), snapshot, home)
    external(receipt, protected, new=mode == "gates")
    require(sha256_file(snapshot / "manifest.json") == MANIFEST, "EXPECTED THE OCTOBER SNAPSHOT")
    verify_checkpoint(home)
    frames = load_snapshot(snapshot)
    series = {s: target_series(frames[s], TASKS[s]) for s in SENSORS}
    dates, probes = calendars(series)
    calendar_hash = hashlib.sha256(json.dumps(dates, sort_keys=True).encode()).hexdigest()
    print("ORDERED CALENDARS SHA256", calendar_hash)
    import torch

    gpu = device(torch.cuda)
    predict, settings = CONTEXT_LLM["qwen3_tuned_d2"].build()
    identity = dict(commit=commit, manifest=MANIFEST, files=FILES, settings=settings, seed=0, stride=STRIDE,
                    gpu=gpu, cuda=torch.version.cuda, python=platform.python_version(), libraries=library_versions(),
                    dates=dates, calendars_sha256=calendar_hash)
    if mode == "run":
        dispatch(identity, snapshot, protected, receipt, Path(extra[0]), extra[1])
        return
    result = gates(predict, torch.cuda, frames, series, probes)
    estimate = projections(result, dates)
    raw = json.dumps(dict(identity=identity, passed=True, projected_hours=estimate, **result),
                     indent=2, allow_nan=False)
    with receipt.open("x") as stream:
        stream.write(raw)
    print("GATE RECEIPT", receipt, sha256_file(receipt), "PROJECTED GPU HOURS", estimate)
