#!/bin/bash
# October LLMTime. Run inside a one-GPU LSF BatchGPU job, using absolute paths and a fresh receipt outside the checkout.
# gates COMMIT SNAPSHOT RECEIPT
# run   COMMIT SNAPSHOT RECEIPT APPROVED_RECEIPT_SHA256 OUT_ROOT
# The separate run command requires the owner's approval of the budget and selected calendar.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
if ! { [[ $# == 4 && $1 == gates ]] || [[ $# == 6 && $1 == run && $5 =~ ^[0-9a-f]{64}$ ]]; }; then
    echo "EXPECTED gates COMMIT SNAPSHOT RECEIPT OR run COMMIT SNAPSHOT RECEIPT DIGEST OUT_ROOT" >&2
    exit 2
fi
[[ $2 =~ ^[0-9a-f]{40}$ ]] || exit 2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HOME=${HF_HOME:-"$PWD/hf_cache"}
export TRANSFORMERS_CACHE="$HF_HOME"
# LSF owns the mask and ordering. Never enumerate host GPUs or replace a missing allocation.
uuid='^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$'
if [[ ! ${LSB_JOBID:-} =~ ^[1-9][0-9]*$ || ${LSB_QUEUE:-} != BatchGPU ||
      ! ( ${CUDA_VISIBLE_DEVICES:-} =~ ^[0-9]+$ || ${CUDA_VISIBLE_DEVICES:-} =~ $uuid ) ]]; then
    echo "EXPECTED ONE LSF BatchGPU DEVICE IN CUDA_VISIBLE_DEVICES" >&2
    exit 1
fi
if [[ ! -x venv-bench/bin/python ]]; then
    echo "venv-bench/bin/python IS NOT EXECUTABLE ON THIS HOST. CHECK THE PYTHON 3.12 TARGET" >&2
    exit 1
fi
exec venv-bench/bin/python -IBu - "$@" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

if sys.version_info[:2] != (3, 12):
    raise SystemExit("EXPECTED THE PYTHON 3.12 BENCHMARK ENVIRONMENT")

sys.path.insert(0, str(Path.cwd()))
from benchmark.models import LLMTIME, MISTRAL_7B, library_versions
from benchmark.snapshot import TIME_FORMAT, git_state, load_snapshot, sha256_file
from benchmark.tasks import HORIZON, QUANTILE_LEVELS, TASKS, context_window, origin_table, target_series
from src.models.local_llm import load_local_model

mode, commit, source, filename, *extra = sys.argv[1:]
snapshot, receipt = Path(source).resolve(), Path(filename)
deployment = git_state()
if deployment.get("from") != "COMMIT file" or deployment["dirty"] is not False or deployment["commit"] != commit:
    raise SystemExit("DEPLOYMENT IS DIRTY OR DOES NOT MATCH THE APPROVED COMMIT")
if mode == "gates" and (receipt.exists() or receipt.is_symlink()):
    raise SystemExit("RECEIPT MUST BE NEW")
manifest = sha256_file(snapshot / "manifest.json")
if manifest != "9e091e7b88ba2ed3891437b7edbdf7f7e0b29c4e5529f98bbdd93376a26a9366":
    raise SystemExit("EXPECTED THE ORIGINAL OCTOBER SNAPSHOT")
model_id, revision = MISTRAL_7B
folder = Path(os.environ["HF_HOME"]) / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision
# LFS bytes are SHA-256. Small files use the repository's Git blob object IDs.
files = {
    "model-00001-of-00002.safetensors": "9742cb4764964155b7a5f35eefad651f590006091ddeb536863d6c5865cca1b9",
    "model-00002-of-00002.safetensors": "9bcf56354ec0c68b5f8e97b4f3b02d16af899a65b0868d6dba5a51c1b30f01cb",
    "tokenizer.model": "dadfd56d766715c61d2ef780a525ab43b8e6da4de6865bda3d95fdef5e134055",
    "tokenizer.json": "1e9f59c515a01088e1f7f72b68ab99f92d15fb96",
    "tokenizer_config.json": "c482ae9f11e5008531fa78cf5d85fee7f5056bb6",
    "special_tokens_map.json": "451134b2ddc2e78555d1e857518c54b4bdc2e87d",
    "config.json": "f4989f072a7f517d01d479eb1685c6e50e014f88",
    "generation_config.json": "2c5f418036a121b3fd432d1bf2b3c5c9daf59fab",
    "model.safetensors.index.json": "1d76bd3b4dd491998e6f67d1a7b181623ebbf7f9",
}
for name, expected in files.items():
    path = folder / name
    if len(expected) == 64:
        actual = sha256_file(path)
    else:
        raw = path.read_bytes()
        actual = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw, usedforsecurity=False).hexdigest()
    if actual != expected:
        raise SystemExit(f"CHECKPOINT FILE MISMATCH {name}")

import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("EXPECTED ONE VISIBLE CUDA DEVICE")
name = torch.cuda.get_device_name(0)
if "A100" not in name.replace("-", " ").split():
    raise SystemExit(f"EXPECTED A100 ON cuda:0, GOT {name}")

# Gates and run can land on different hosts. The job log keeps the worker's identity, outside the receipt comparison.
try:
    driver = Path("/proc/driver/nvidia/version").read_text().partition("\n")[0].strip() or "unknown"
except (OSError, UnicodeError):
    driver = "unknown"
print("WORKER", json.dumps(dict(host=platform.node(), job=os.environ["LSB_JOBID"], gpu=name,
                                driver=driver, python=platform.python_version())), flush=True)

# Only logical device zero is in the allocation. Check now and after at most twelve five-minute waits.
for attempt in range(13):
    free, _ = torch.cuda.mem_get_info(0)
    if free >= 30000 * 2**20:
        break
    if attempt == 12:
        raise SystemExit("ASSIGNED A100 HAS LESS THAN 30000 MiB FREE")
    time.sleep(300)

frames = load_snapshot(snapshot)
series, dates = {}, {}
for sensor, size in (("STUTZERBACH_WEATHER_STATION", 213), ("EISHALLE", 221)):
    task = TASKS[sensor]
    series[sensor] = target_series(frames[sensor], task)
    grid = origin_table(series[sensor], task, "test", (14,))
    dates[sensor] = list(grid.loc[grid.valid, "origin"])
    if len(dates[sensor]) != size:
        raise SystemExit("UNEXPECTED ORIGIN COUNT")

# Hash exactly the ordered CSV that the report independently reconstructs.
def calendar_hash(stride: int) -> str:
    rows = ["sensor,valid_position,origin_utc\n"]
    for sensor, origins in dates.items():
        rows.extend(f"{sensor},{i},{origins[i].strftime(TIME_FORMAT)}\n" for i in range(0, len(origins), stride))
    return hashlib.sha256("".join(rows).encode()).hexdigest()


identity = dict(commit=commit, manifest=manifest, model=model_id, revision=revision, files=files,
                gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, libraries=library_versions(),
                calendars={str(k): calendar_hash(k) for k in (1, 2)})
if mode == "run":
    raw = receipt.read_bytes()
    if hashlib.sha256(raw).hexdigest() != extra[0]:
        raise SystemExit("GATE RECEIPT DIGEST MISMATCH")
    saved = json.loads(raw)
    stride = saved["stride"]
    if (identity != saved["identity"] or type(stride) is not int or stride not in (1, 2)
            or saved["passed"] is not True or saved["projected_hours"][str(stride)] > 30):
        raise SystemExit("GATE RECEIPT DOES NOT PERMIT THIS RUN")
    output = Path(extra[1]).resolve()
    if output.is_relative_to(Path.cwd()) or output.is_relative_to(snapshot):
        raise SystemExit("UNSAFE OUTPUT DESTINATION")
    from scripts.run_harness import main
    sys.argv = ["run_harness.py", "--snapshot", str(snapshot), "--out", str(output), "--model", "llmtime_mistral7b",
                "--origin-stride", str(stride), "--sensors", *dates]
    main()
    raise SystemExit(0)

# W' and a fixture smoke check. The forecaster's own device and precision give the cache key generation uses.
from src.data_access.data_loader import load_sensor_series_from_json
from unittest.mock import patch

predict, params = LLMTIME["llmtime_mistral7b"].build()
start = time.perf_counter()
model, tokenizer = load_local_model(model_id, device=params["device"], dtype=params["dtype"], revision=revision)
torch.cuda.synchronize()
cold = time.perf_counter() - start
if model.training or any(p.dtype != torch.float16 or p.device.type != "cuda" for p in model.parameters()):
    raise SystemExit("UNEXPECTED WEIGHT PLACEMENT OR PRECISION")
fixture = load_sensor_series_from_json("data/temp_14day_sensbee_data.json", "temperature")
generated = []
generate = model.generate


# Count generated token IDs without changing sampling, prompt encoding or decoded strings.
def measured(**kwargs):
    output = generate(**kwargs)
    tokens = kwargs["input_ids"].shape[1]
    generated.append([tokens, output.shape[1] - tokens])
    return output


# T measures a complete five-sample origin. D repeats it with seed zero.
def measure(context) -> dict:
    generated.clear()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    values, status = predict([context], HORIZON, QUANTILE_LEVELS, 0)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    counts = predict.drain_diagnostics()
    if status not in (["ok"], ["fallback"]) or len(generated) != 5 or counts["completions"] != 5:
        raise SystemExit("INCOMPLETE GATE GENERATION")
    return dict(seconds=elapsed, peak_bytes=torch.cuda.max_memory_allocated(), tokens=generated.copy(),
                status=status[0], counts=counts, forecast_sha256=hashlib.sha256(values.tobytes()).hexdigest())


measurements = {}
with patch.object(model, "generate", measured):
    smoke = measure(fixture.iloc[-14 * 96:])
    for sensor, origins in dates.items():
        context = context_window(series[sensor], origins[0], 14 * 96)
        first, repeat = measure(context), measure(context)
        if any(first[k] != repeat[k] for k in ("forecast_sha256", "status", "counts", "tokens")):
            # Keep the evidence in the job log. A mismatch writes no receipt.
            failed = dict(sensor=sensor, origin=origins[0].isoformat(), first=first, repeat=repeat)
            print(json.dumps(dict(identity=identity, settings=params, cold_seconds=cold, fixture=smoke,
                                  measurements=measurements, failed=failed), indent=2), flush=True)
            raise SystemExit(f"DETERMINISM FAILED FOR {sensor}")
        measurements[sensor] = dict(origin=origins[0].isoformat(), count=len(origins), first=first, repeat=repeat)
hours = {str(k): (cold + sum(len(dates[s][::k]) * measurements[s]["first"]["seconds"] for s in dates)) / 3600
         for k in (1, 2)}
stride = 1 if hours["1"] <= 30 else 2
result = dict(identity=identity, settings=params, cold_seconds=cold, fixture=smoke, measurements=measurements,
              projected_hours=hours, stride=stride, passed=hours[str(stride)] <= 30)
with receipt.open("x") as stream:
    json.dump(result, stream, indent=2, allow_nan=False)
print("GATE RECEIPT", receipt, sha256_file(receipt), "PROJECTED GPU HOURS", hours)
if not result["passed"]:
    raise SystemExit("REVISED COMPUTE AUTHORIZATION REQUIRED")
PY
