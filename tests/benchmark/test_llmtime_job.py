# The job boundary uses a temporary deployment with no network, real GPU or model.
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import create_autospec, patch

import pytest

from benchmark.snapshot import sha256_file

JOB = Path(__file__).resolve().parents[2] / "hpc_setup/jobs/llmtime.sh"
PROGRAM = JOB.read_text().split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
CUDA_CHECK = PROGRAM[PROGRAM.index("import torch\n"):PROGRAM.index("frames = load_snapshot")]
A100 = "NVIDIA A100 80GB PCIe"


# Make an unassigned A100 look more attractive and capture the environment at interpreter entry.
def _launch(tmp_path, args, mask="0", order=None, job_id="42", queue="BatchGPU", broken=False):
    job = tmp_path / "hpc_setup/jobs/llmtime.sh"
    job.parent.mkdir(parents=True)
    shutil.copyfile(JOB, job)
    folder = tmp_path / "venv-bench/bin"
    folder.mkdir(parents=True)
    for name, body in {
        "nvidia-smi": 'touch queried; printf "0, NVIDIA A100, 30100\\n2, NVIDIA A100, 40000\\n"',
        "python": 'echo "$CUDA_VISIBLE_DEVICES ${CUDA_DEVICE_ORDER-unset} $HF_HUB_OFFLINE $TRANSFORMERS_OFFLINE $*"'
                  ' >> invocation; cat > gate.py',
    }.items():
        tool = folder / name
        if name == "python" and broken:
            tool.symlink_to(tmp_path / "missing-python3.12")
        else:
            tool.write_text("#!/bin/bash\n" + body + "\n")
            tool.chmod(0o700)
    env = {"PATH": str(folder) + os.pathsep + os.defpath, "LSB_JOBID": job_id, "LSB_QUEUE": queue}
    if mask is not None:
        env["CUDA_VISIBLE_DEVICES"] = mask
    if order is not None:
        env["CUDA_DEVICE_ORDER"] = order
    return subprocess.run(["bash", str(job), *args], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=5)


# Preserve both the mask and ordering, including an unset order. The job must never scan other devices.
@pytest.mark.parametrize("mode,mask,order", [
    ("gates", "0", None),
    ("run", "2", "FASTEST_FIRST"),
    ("gates", "GPU-12345678-1234-1234-1234-123456789abc", "PCI_BUS_ID"),
])
def test_llmtime_job_boundary(tmp_path, mode, mask, order):
    args = [mode, "a" * 40, "snapshot dir", "receipt.json"]
    if mode == "run":
        args.extend(["b" * 64, "out"])
    proc = _launch(tmp_path, args, mask, order)
    assert proc.returncode == 0, proc.stderr
    expected = f"{mask} {order or 'unset'} 1 1 -IBu - " + " ".join(args)
    assert (tmp_path / "invocation").read_text().splitlines() == [expected]
    assert not (tmp_path / "queried").exists()
    compile((tmp_path / "gate.py").read_text(), str(JOB), "exec")


# Fail before interpreter entry even if there is another idle GPU.
@pytest.mark.parametrize("mode,options", [
    ("unknown", {}), ("run", {}), ("gates", {"job_id": ""}), ("gates", {"queue": "other"}),
    ("gates", {"mask": None}), ("gates", {"mask": ""}), ("gates", {"mask": "0,2"}),
    ("gates", {"mask": "-1"}), ("gates", {"mask": "GPU-bad"}), ("gates", {"broken": True}),
])
def test_invalid_launch(tmp_path, mode, options):
    proc = _launch(tmp_path, [mode, "a" * 40, "snapshot dir", "receipt.json"], **options)
    assert proc.returncode != 0
    assert not (tmp_path / "invocation").exists() and not (tmp_path / "queried").exists()
    if options.get("broken"):
        assert "venv-bench/bin/python" in proc.stderr and "3.12" in proc.stderr


# Refuse an incompatible interpreter before importing any package from the deployment.
def test_incompatible_python(monkeypatch):
    startup = PROGRAM[:PROGRAM.index("sys.path.insert")]
    monkeypatch.setitem(sys.modules, "sys", SimpleNamespace(version_info=(3, 11, 0)))
    with pytest.raises(SystemExit, match="3.12"):
        exec(startup, {})


# Execute the actual CUDA check, with no delay and a finite sequence of readings from the logical device.
@pytest.mark.parametrize("available,count,name,free,waits,error", [
    (False, 1, A100, [], 0, "CUDA"),
    (True, 0, A100, [], 0, "ONE VISIBLE"),
    (True, 2, A100, [], 0, "ONE VISIBLE"),
    (True, 1, "NVIDIA RTX A1000", [], 0, "A100"),
    (True, 1, A100, [29999] * 13, 12, "30000"),
    (True, 1, A100, [29999] * 12 + [30000], 12, None),
    (True, 1, A100, [30000], 0, None),
])
def test_assigned_gpu(monkeypatch, available, count, name, free, waits, error):
    readings = iter(free)
    devices, delays = [], []

    def memory(device):
        devices.append(device)
        return next(readings) * 2**20, 81920 * 2**20

    cuda = SimpleNamespace(is_available=lambda: available, device_count=lambda: count,
                           get_device_name=lambda device: name, mem_get_info=memory)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setenv("LSB_JOBID", "42")
    scope = dict(json=json, os=os, Path=Path, platform=platform, time=time)
    with patch.object(time, "sleep", autospec=True, side_effect=delays.append):
        if error:
            with pytest.raises(SystemExit, match=error):
                exec(CUDA_CHECK, scope)
        else:
            exec(CUDA_CHECK, scope)
    assert devices == [0] * len(free) and delays == [300] * waits


# Optional driver metadata must not prevent the memory check or the worker log.
@pytest.mark.parametrize("driver,expected", [
    ("NVRM version: 595.91.07\nGCC version: 11\n", "NVRM version: 595.91.07"),
    (None, "unknown"),
    ("", "unknown"),
    (PermissionError, "unknown"),
])
def test_worker_record(tmp_path, monkeypatch, capsys, driver, expected):
    version = tmp_path / "version"
    if driver is PermissionError:
        version = create_autospec(Path, instance=True)
        version.exists.return_value = True
        version.read_text.side_effect = PermissionError
    elif driver is not None:
        version.write_text(driver)
    cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1, get_device_name=lambda device: A100,
                           mem_get_info=lambda device: (0, 0))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setenv("LSB_JOBID", "42")
    scope = dict(json=json, os=os, platform=platform, time=time,
                 Path=lambda path: {"/proc/driver/nvidia/version": version}[path])
    with patch.object(time, "sleep", autospec=True), pytest.raises(SystemExit, match="30000"):
        exec(CUDA_CHECK, scope)
    label, record = capsys.readouterr().out.split(" ", 1)
    assert label == "WORKER" and json.loads(record) == dict(
        host=platform.node(), job="42", gpu=A100, driver=expected, python=platform.python_version())


# A corrupted local shard must stop the job before the model is loaded.
def test_checkpoint_mismatch(tmp_path):
    shard = tmp_path / "part.safetensors"
    shard.write_bytes(b"truncated")
    check = PROGRAM[PROGRAM.index("for name, expected in files.items()"):PROGRAM.index("import torch\n")]
    with pytest.raises(SystemExit, match="CHECKPOINT FILE MISMATCH"):
        exec(check, dict(folder=tmp_path, files={shard.name: "a" * 64}, sha256_file=sha256_file))


# Build the identity as gates does, then exercise the run branch through the real dispatch boundary.
# A failed gate or a projection above 30 GPU-hours stops the run even with the approved digest.
@pytest.mark.parametrize("gpu,bad_digest,passed,hours,error", [
    ("NVIDIA A100-PCIE-40GB", False, True, 8, "DOES NOT PERMIT"),
    (A100, True, True, 8, "DIGEST MISMATCH"),
    (A100, False, False, 8, "DOES NOT PERMIT"),
    (A100, False, True, 30.5, "DOES NOT PERMIT"),
    (A100, False, True, 30, None),
])
def test_receipt_before_dispatch(tmp_path, monkeypatch, gpu, bad_digest, passed, hours, error):
    from scripts import run_harness
    receipt = tmp_path / "receipt.json"
    job = PROGRAM[PROGRAM.index("# Hash exactly"):PROGRAM.index("# W' and a fixture smoke check.")]
    cuda = SimpleNamespace(get_device_name=lambda device: A100)
    scope = dict(mode="gates", torch=SimpleNamespace(cuda=cuda, version=SimpleNamespace(cuda="12")),
                 dates={"station": []}, commit="a" * 40, manifest="manifest", model_id="model",
                 revision="revision", files={}, library_versions=lambda: {}, receipt=receipt,
                 hashlib=hashlib, json=json, Path=Path, snapshot=tmp_path / "snapshot", sys=sys)
    exec(job, scope)
    assert scope["identity"]["gpu"] == A100
    receipt.write_text(json.dumps(dict(identity=scope["identity"], stride=1, passed=passed, projected_hours={"1": hours})))
    cuda.get_device_name = lambda device: gpu
    scope.update(mode="run", extra=["0" * 64 if bad_digest else sha256_file(receipt), str(tmp_path / "out")])
    monkeypatch.setattr(sys, "argv", [])
    with patch.object(run_harness, "main", autospec=True) as launch:
        with pytest.raises(SystemExit) as stopped:
            exec(job, scope)
        if error:
            assert error in str(stopped.value)
            launch.assert_not_called()
        else:
            assert stopped.value.code == 0
            launch.assert_called_once_with()
            assert sys.argv[-4:] == ["--origin-stride", "1", "--sensors", "station"]
