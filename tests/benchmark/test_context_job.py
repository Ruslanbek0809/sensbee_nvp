# Exercise both sides of the Qwen job boundary with synthetic Hub, scheduler and CUDA responses.
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace as Stub
from unittest.mock import Mock, patch
import uuid

import numpy as np
import pandas as pd
import pytest

from hpc_setup import context_job as job, download_models as download, qwen_checkpoint as checkpoint
from src.models import local_llm

ROOT = Path(__file__).resolve().parents[2]


# Build a miniature Hub cache with both Git blobs and LFS objects.
@pytest.fixture
def cache(tmp_path, monkeypatch):
    model, rev = checkpoint.QWEN3_14B
    root = tmp_path / ("models--" + model.replace("/", "--"))
    folder = root / "snapshots" / rev
    folder.mkdir(parents=True)
    (root / "blobs").mkdir()
    blob = hashlib.sha1(b"blob 2\0{}", usedforsecurity=False).hexdigest()
    shard = hashlib.sha256(b"weights").hexdigest()
    (folder / "tokenizer_config.json").write_bytes(b"{}")
    (root / "blobs" / shard).write_bytes(b"weights")
    (folder / "model.safetensors").symlink_to("../../blobs/" + shard)
    monkeypatch.setattr(checkpoint, "FILES", {"tokenizer_config.json": blob, "model.safetensors": shard})
    return folder


# Exercise the downloader through the registry and forbid fetching a changed revision, including nested code.
def test_qwen_download(cache, monkeypatch, tmp_path):
    model, rev = checkpoint.QWEN3_14B
    config, shard = checkpoint.FILES.values()
    info = Stub(id=model, sha=rev, siblings=[Stub(rfilename="tokenizer_config.json", blob_id=config, lfs=None),
                                            Stub(rfilename="model.safetensors", lfs=Stub(sha256=shard))])
    api = Stub(model_info=Mock(return_value=info))
    fetch = Mock(return_value=str(cache))
    monkeypatch.setitem(sys.modules, "huggingface_hub", Stub(HfApi=lambda: api, snapshot_download=fetch))
    args = ("qwen3_14b", *download.pinned_models()["qwen3_14b"], str(tmp_path))
    assert download.download_pinned(*args)
    api.model_info.assert_called_once_with(model, revision=rev, files_metadata=True)
    fetch.assert_called_once_with(model, revision=rev, cache_dir=str(tmp_path))
    info.siblings.append(Stub(rfilename="nested/modeling.py", blob_id=config, lfs=None))
    with pytest.raises(ValueError, match="FILE LIST"):
        download.download_pinned(*args)
    assert fetch.call_count == 1


# No arbitrary links, code, missing files or edits to either kind of content.
def test_checkpoint_cache(cache, tmp_path):
    checkpoint.verify_checkpoint(tmp_path)
    config, shard = cache / "tokenizer_config.json", cache / "model.safetensors"
    for path in (config, shard):
        raw = path.read_bytes()
        path.write_bytes(raw[::-1])
        with pytest.raises(ValueError, match="FILE MISMATCH"):
            checkpoint.verify_checkpoint(tmp_path)
        path.write_bytes(raw)
    extra = cache / "modeling.py"
    extra.touch()
    with pytest.raises(ValueError, match="SNAPSHOT"):
        checkpoint.verify_checkpoint(tmp_path)
    extra.unlink()
    config.unlink()
    with pytest.raises(ValueError, match="SNAPSHOT"):
        checkpoint.verify_checkpoint(tmp_path)
    outside = tmp_path / "outside"
    outside.write_bytes(b"{}")
    config.symlink_to(outside)
    with pytest.raises(ValueError, match="LINK"):
        checkpoint.verify_checkpoint(tmp_path)


# Verify the environment as seen by the interpreter in both modes, with no executable GPU tools.
def test_job_boundary(tmp_path):
    script = tmp_path / "hpc_setup/jobs/llm_context.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "hpc_setup/jobs/llm_context.sh", script)
    python = tmp_path / "venv-bench/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text('#!/bin/bash\necho "$CUDA_VISIBLE_DEVICES $CUDA_DEVICE_ORDER $HF_HUB_OFFLINE '
                      '$TRANSFORMERS_OFFLINE $TRANSFORMERS_CACHE $1 $4"\n')
    python.chmod(0o700)
    env = dict(PATH=os.defpath, LSB_JOBID="42", LSB_QUEUE="BatchGPU", CUDA_VISIBLE_DEVICES="2",
               CUDA_DEVICE_ORDER="PCI_BUS_ID", HF_HOME="/cache", TRANSFORMERS_CACHE="/other")
    for mode, args in (("gates", []), ("run", ["request", "b" * 64])):
        cmd = ["bash", str(script), mode, "a" * 40, "snapshot", "receipt", *args]
        assert subprocess.check_output(cmd, env=env, text=True).strip() == f"2 PCI_BUS_ID 1 1 /cache -IBu {mode}"
        for bad, reason in ((dict(LSB_QUEUE="other"), "LSB_QUEUE"), (dict(LSB_JOBID=""), "LSB_JOBID"),
                            (dict(CUDA_VISIBLE_DEVICES="0,2"), "CUDA_VISIBLE_DEVICES"),
                            (dict(CUDA_VISIBLE_DEVICES=""), "CUDA_VISIBLE_DEVICES"), (dict(HF_HOME=""), "HF_HOME")):
            proc = subprocess.run(cmd, env={**env, **bad}, capture_output=True, text=True, timeout=5)
            assert proc.returncode and not proc.stdout and reason in proc.stderr
        proc = subprocess.run([*cmd[:3], "main", *cmd[4:]], env=env, capture_output=True, text=True, timeout=5)
        assert proc.returncode and not proc.stdout and "COMMIT" in proc.stderr
    python.chmod(0o600)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=5)
    assert proc.returncode and "NOT EXECUTABLE" in proc.stderr


# Check the actual effective allocation, visible UUID and free-memory floor on logical zero.
def test_device(monkeypatch):
    ident = uuid.uuid4()
    cuda = Stub(is_available=lambda: True, device_count=lambda: 1, is_bf16_supported=lambda: True,
                get_device_properties=lambda i: Stub(uuid=ident), get_device_name=lambda i: "NVIDIA A100-SXM4-40GB",
                mem_get_info=lambda i: (39000 * 2**20, 40441 * 2**20))
    monkeypatch.setenv("LSB_JOBID", "42")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("LSF_BINDIR", "/lsf")
    gpu = "num=1:mode=exclusive_process:mps=no:j_exclusive=yes:gmem=39936.00"
    host = job.platform.node().split(".")[0]
    resource = "ngpus_physical=1.00:gmem=39936.00 span[hosts=1]"
    live = (f"Job <42>, Status <RUN>, Queue <BatchGPU>, Allocated 6 Slot(s) on Host(s) <6*{host}>\n"
            f"{host}:gpus=2; N\nRESOURCE REQUIREMENT DETAILS:\nCombined: {resource}\nEffective: {resource}\n"
            f"GPU REQUIREMENT DETAILS:\nCombined: {gpu}\nEffective: {gpu}\n")
    row = f"2, GPU-{ident}, 595.91.07"
    with patch.object(subprocess, "check_output", autospec=True) as command:
        command.side_effect = [row, live, row, live[:-8] + "30720.00", row, live, row]
        assert job.device(cuda)["driver"] == "595.91.07"
        assert command.call_args_list[0].args[0][1:3] == ["-i", f"GPU-{ident}"]
        with pytest.raises(ValueError, match="ALLOCATION"):
            job.device(cuda)
        cuda.mem_get_info = lambda i: (38999 * 2**20, 40441 * 2**20)
        with pytest.raises(ValueError, match="39000"):
            job.device(cuda)
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        with pytest.raises(ValueError, match="MASK"):
            job.device(cuda)
        cuda.device_count = lambda: 2
        with pytest.raises(ValueError, match="ONE CUDA"):
            job.device(cuda)


# Invalid origins must be removed before taking every fifth date. Use different first and repeat timings.
def test_calendars_and_hours():
    # Insert one invalid origin before the grid.
    def grid(series, task, period, contexts):
        count = job.SIZES[period][series]
        return pd.DataFrame(dict(origin=pd.date_range("2026-03-01", periods=count+1, freq="6h"),
                                 valid=[False] + [True] * count))

    with patch.object(job, "origin_table", autospec=True, side_effect=grid):
        dates, probes = job.calendars({s: s for s in job.SENSORS})
    assert dates["validation"][job.STATION][1].startswith("2026-03-02T12:")
    assert probes == {job.STATION: pd.Timestamp("2026-03-10 12:00"), job.HALL: pd.Timestamp("2026-03-26 06:00")}
    result = dict(cold_seconds=9, measurements={s: dict(first=dict(seconds=t), repeat=dict(seconds=99))
                                                for s, t in zip(job.SENSORS, [2, 3])})
    hours = job.projections(result, dates)
    assert hours["validation"] == pytest.approx(2 * (9 + 21*2 + 22*3) / 3600)
    assert hours["october"]["same_pick"] == pytest.approx(2 * (9 + 213*2 + 221*3) / 3600)
    assert hours["october"]["different_picks"] == pytest.approx((27 + 2*(213*2 + 221*3)) / 3600)
    assert hours["january_same_workload_only"] == hours["october"]


# Exercise real chat sampling calls, parser, counters, W/T/D and the receipt boundary with a tiny stand-in.
def test_job_gates(monkeypatch, tmp_path, capsys):
    commit = "a" * 40
    home, snapshot, receipt = tmp_path / "cache", tmp_path / "snapshot", tmp_path / "receipt"
    snapshot.mkdir()
    (snapshot / "manifest.json").write_text("manifest")
    for key in ("HF_HOME", "TRANSFORMERS_CACHE"):
        monkeypatch.setenv(key, str(home))
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.setenv(key, "1")
    state = {"from": "COMMIT file", "dirty": False, "commit": commit}
    monkeypatch.setattr(job, "git_state", lambda: state)
    monkeypatch.setattr(job, "MANIFEST", job.sha256_file(snapshot / "manifest.json"))
    monkeypatch.setattr(job, "verify_checkpoint", Mock())
    history = pd.Series(1., index=pd.date_range("2026-03-01", periods=2688, freq="15min"))
    frames = dict.fromkeys([*job.SENSORS, *job.prompts.NEIGHBOURS[job.STATION]], history)
    monkeypatch.setattr(job, "load_snapshot", lambda p: frames)
    monkeypatch.setattr(job, "target_series", lambda series, task: series)
    monkeypatch.setattr(job, "bucket_15min", lambda frame, column, agg: frame)
    dates = {p: dict.fromkeys(job.SENSORS, ["date"]) for p in job.STRIDE}
    monkeypatch.setattr(job, "calendars", lambda series: (dates, dict.fromkeys(job.SENSORS, pd.Timestamp("2026-03-29"))))
    monkeypatch.setattr(job, "device", lambda cuda: {})
    seeds, calls = [], []
    cuda = Stub(synchronize=lambda: None, reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 123)
    torch = Stub(cuda=cuda, manual_seed=seeds.append, no_grad=nullcontext, bfloat16="bf16", version=Stub(cuda="12"))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(local_llm, "get_device_backend", lambda: "cuda")
    monkeypatch.setattr(job.chat, "allowed_token_ids", lambda tokenizer: {1, 2})

    class Tokenizer:
        eos_token_id, pad_token_id = 151645, 151643

        def __len__(self):
            return 151669

        def apply_chat_template(self, messages, **options):
            text = messages[-1]["content"]
            width = 8175 if "Neighbouring hourly" in text else 4267 if "Recently occupied" in text else 32
            return Stub(to=lambda device: {"input_ids": np.zeros((1, width), dtype=int)})

        def decode(self, ids, **options):
            return ",".join(["1"] * 96)

    # Every normal forecast that reached the job log, in order.
    def logged():
        lines = capsys.readouterr().out.splitlines()
        return [json.loads(line.removeprefix("MEASURED ")) for line in lines if line.startswith("MEASURED {")]

    # Equal decoded text can hide a different first token. Memory can run out in a normal batch or at full length.
    def generate(input_ids, num_return_sequences, max_new_tokens, min_new_tokens=0, **options):
        calls.append((input_ids.shape[1], num_return_sequences, max_new_tokens, min_new_tokens))
        rows = np.ones((num_return_sequences, input_ids.shape[1] + (min_new_tokens or 3)), dtype=int)
        rows[:, -2:] = [151645, 151643]
        if len(calls) == 5 and fault == "mismatch":
            rows[0, -3] = 2
        if (len(calls) == 4 and fault == "batch") or (min_new_tokens and fault == "capacity"):
            raise RuntimeError("OUT OF MEMORY")
        return rows

    weight = Stub(device="cuda:0", dtype="bf16")
    model = Stub(generate=generate, device="cuda:0", training=False, parameters=lambda: [weight],
                 generation_config=Stub(eos_token_id=[151645, 151643], pad_token_id=151643),
                 config=Stub(vocab_size=151936))
    args = ("gates", commit, str(snapshot), str(receipt))
    with patch.object(local_llm, "load_local_model", autospec=True, return_value=(model, Tokenizer())) as load:
        state["dirty"] = True
        with pytest.raises(ValueError, match="DEPLOYMENT"):
            job.main(*args)
        load.assert_not_called()
        state["dirty"] = False
        weight.dtype = "float16"
        with pytest.raises(ValueError, match="BF16"):
            job.main(*args)
        weight.dtype = "bf16"
        fault = "mismatch"
        with pytest.raises(ValueError, match="answers_sha256"):
            job.main(*args)
        fixture, first, repeat = logged()
        assert first["answers_sha256"] != repeat["answers_sha256"]
        assert first["forecast_sha256"] == repeat["forecast_sha256"]
        calls.clear()
        fault = "batch"
        with pytest.raises(ValueError, match="INCOMPLETE"):
            job.main(*args)
        fixture, first = logged()
        assert first["counts"]["generation_failures"] == 1 and first["output_tokens"] == [2] * 5
        calls.clear()
        fault = "capacity"
        with pytest.raises(RuntimeError, match="MEMORY"):
            job.main(*args)
        fixture, first, repeat = logged()
        assert first["peak_bytes"] == repeat["peak_bytes"] == 123
        assert not receipt.exists()
        fault = None
        calls.clear()
        seeds.clear()
        job.main(*args)
        assert seeds == [0] * 5
        assert calls == [(32, 5, 1024, 0)] * 2 + sum(
            ([(w, 5, 1024, 0)] * 4 + [(w, 5, 1024, 1024)] for w in (8175, 4267)), [])
        saved = json.loads(receipt.read_bytes())
        assert saved["passed"] and saved["measurements"][job.STATION]["first"]["output_tokens"] == [2] * 10
        assert saved["measurements"][job.HALL]["capacity"]["peak_bytes"] == 123
        with pytest.raises(ValueError, match="STATE"):
            job.main(*args)

        # The same process identity must survive the JSON receipt and reach the harness without loading the model.
        from scripts import run_harness
        request, output = tmp_path / "request", tmp_path / "output"
        request.write_text(json.dumps(dict(receipt_sha256=job.sha256_file(receipt), period="validation",
                                           model="qwen3_tuned_d2", sensors=job.SENSORS, picks={}, budget_hours=1,
                                           output=str(output))))
        args = ("run", *args[1:], str(request), job.sha256_file(request))
        load.reset_mock()
        with patch.object(run_harness, "main", autospec=True) as launch:
            monkeypatch.setattr(job, "device", lambda cuda: {"driver": "other"})
            with pytest.raises(ValueError, match="GATES DO NOT MATCH"):
                job.main(*args)
            launch.assert_not_called()
            monkeypatch.setattr(job, "device", lambda cuda: {})
            job.main(*args)
            launch.assert_called_once_with()
        assert output.is_dir()
        load.assert_not_called()


# Feed real request and receipt bytes to the last boundary before the harness. Even rehashed bad plans must stop.
def test_authorized_dispatch(tmp_path):
    from scripts import run_harness
    receipt, request = tmp_path / "receipt", tmp_path / "request"
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    identity = dict(commit="a"*40, dates={p: dict.fromkeys(job.SENSORS, ["d"]) for p in job.STRIDE})
    saved = dict(passed=True, identity=identity, cold_seconds=10,
                 measurements={s: dict(first=dict(seconds=1)) for s in job.SENSORS})
    plan = dict(period="validation", model="qwen3_tuned_d1", sensors=job.SENSORS,
                picks={}, budget_hours=12/3600, output=str(tmp_path / "valid"))

    # Sign the exact test payload including any deliberately invalid fields.
    def dispatch(overrides=None, receipt_fields=None, bad_digest=False):
        receipt.write_text(json.dumps({**saved, **(receipt_fields or {})}))
        request.write_text(json.dumps(dict(receipt_sha256=job.sha256_file(receipt), **plan) | (overrides or {})))
        digest = "b"*64 if bad_digest else job.sha256_file(request)
        job.dispatch(identity, snapshot, (snapshot,), receipt, request, digest)

    launches = []
    with patch.object(run_harness, "main", autospec=True, side_effect=lambda: launches.append(sys.argv.copy())):
        with pytest.raises(ValueError, match="DIGEST"):
            dispatch(bad_digest=True)
        for key, value, reason in [
            ("receipt_sha256", "0"*64, "DIGEST"), ("model", "qwen3_d0", "VALIDATION"),
            ("budget_hours", 11/3600, "BUDGET"), ("budget_hours", float("nan"), "BUDGET"),
            ("output", str(snapshot / "results"), "UNSAFE"), ("period", "january", "PICKS")
        ]:
            with pytest.raises(ValueError, match=reason):
                dispatch({key: value})
        for fields in ({"passed": False}, {"identity": dict(identity, commit="c"*40)}):
            with pytest.raises(ValueError, match="GATES"):
                dispatch(receipt_fields=fields)
        assert not launches
        dispatch()
        assert launches[0][-10:] == ["14", "--period", "validation", "--origin-stride", "5", "--seed", "0",
                                     "--sensors", *job.SENSORS]
        with pytest.raises(ValueError, match="STATE"):
            dispatch()
        plan.update(period="test", picks=dict(zip(job.SENSORS, job.CANDIDATES)), output=str(tmp_path / "test"))
        with pytest.raises(ValueError, match="PICKS"):
            dispatch()
        dispatch(dict(sensors=[job.STATION]))
        dispatch(dict(output=str(tmp_path / "reference"), model="qwen3_d0"))
        assert launches[1][-5:] == ["1", "--seed", "0", "--sensors", job.STATION]
        assert launches[2][-3:] == ["--sensors", *job.SENSORS]
        assert len(launches) == 3
