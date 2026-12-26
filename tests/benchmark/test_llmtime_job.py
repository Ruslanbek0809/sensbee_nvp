# The job boundary uses a temporary deployment with no network, real GPU or model.
import os
from pathlib import Path
import shutil
import subprocess

import pytest

JOB = Path(__file__).resolve().parents[2] / "hpc_setup/jobs/llmtime.sh"


# Simulate scheduler-free GPU selection and capture exactly one offline interpreter invocation.
@pytest.mark.parametrize("mode,devices,waits,success", [
    ("gates", "0, Tesla T4, 31000\n2, NVIDIA A100, 30100", 0, True),
    ("run", "1, NVIDIA A100, 30100\n2, NVIDIA A100, 40000", 0, True),
    ("gates", "0, NVIDIA A100, 29999", 12, False),
    ("run", "2, NVIDIA A100, 30100", 0, False),
    ("unknown", "2, NVIDIA A100, 30100", 0, False),
])
def test_llmtime_job_boundary(tmp_path, mode, devices, waits, success):
    job = tmp_path / "hpc_setup/jobs/llmtime.sh"
    job.parent.mkdir(parents=True)
    shutil.copyfile(JOB, job)
    folder = tmp_path / "venv-bench/bin"
    folder.mkdir(parents=True)
    for name, body in {
        "nvidia-smi": 'echo "$DEVICES"',
        "sleep": 'test "$1" = 300 || exit 1; echo wait >> waits',
        "python": 'echo "$CUDA_VISIBLE_DEVICES $HF_HUB_OFFLINE $TRANSFORMERS_OFFLINE $*" > invocation; cat > gate.py',
    }.items():
        tool = folder / name
        tool.write_text("#!/bin/bash\n" + body + "\n")
        tool.chmod(0o700)
    args = [mode, "a" * 40, "snapshot dir", "receipt.json"]
    if mode == "run" and success:
        args.extend(["b" * 64, "out"])
    env = {"PATH": str(folder) + os.pathsep + os.defpath, "DEVICES": devices}
    proc = subprocess.run(["bash", str(job), *args], env=env, cwd=tmp_path, capture_output=True, timeout=5)
    assert (proc.returncode == 0) == success
    assert (tmp_path / "invocation").exists() == success
    assert ((tmp_path / "waits").read_text().splitlines() if (tmp_path / "waits").exists() else []) == ["wait"] * waits
    if success:
        assert (tmp_path / "invocation").read_text().strip() == "2 1 1 -IBu - " + " ".join(args)
        compile((tmp_path / "gate.py").read_text(), str(job), "exec")
