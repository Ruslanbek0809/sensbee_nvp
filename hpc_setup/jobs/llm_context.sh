#!/bin/bash
# October Qwen on one LSF GPU. Use new absolute paths outside the deployment, snapshot and cache.
# gates COMMIT SNAPSHOT RECEIPT
# run   COMMIT SNAPSHOT RECEIPT REQUEST_JSON APPROVED_REQUEST_SHA256
# Each approved request binds the receipt digest, period, model, sensors, picks, budget and output.
set -euo pipefail
umask 077
cd -P "$(dirname "$0")/../.."
if ! { [[ $# == 4 && $1 == gates ]] || [[ $# == 6 && $1 == run && $6 =~ ^[0-9a-f]{64}$ ]]; }; then
    echo "EXPECTED gates COMMIT SNAPSHOT RECEIPT OR run COMMIT SNAPSHOT RECEIPT REQUEST DIGEST" >&2
    exit 2
fi
# Name the cause of every refusal. The owner sees only the job log.
refuse() { echo "$1" >&2; exit 2; }
uuid='^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$'
[[ $2 =~ ^[0-9a-f]{40}$ ]] || refuse "COMMIT IS NOT A FULL HASH"
[[ ${LSB_JOBID:-} =~ ^[1-9][0-9]*$ ]] || refuse "NO LSF JOB IN LSB_JOBID"
[[ ${LSB_QUEUE:-} == BatchGPU ]] || refuse "LSB_QUEUE IS NOT BatchGPU"
[[ ${CUDA_VISIBLE_DEVICES:-} =~ ^[0-9]+$ || ${CUDA_VISIBLE_DEVICES:-} =~ $uuid ]] ||
    refuse "EXPECTED ONE LSF DEVICE IN CUDA_VISIBLE_DEVICES"
[[ ${HF_HOME:-} == /* ]] || refuse "HF_HOME IS NOT AN ABSOLUTE PATH"
[[ -x venv-bench/bin/python ]] ||
    refuse "venv-bench/bin/python IS NOT EXECUTABLE ON THIS HOST. CHECK THE PYTHON 3.12 TARGET"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TRANSFORMERS_CACHE="$HF_HOME" HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHON_DOTENV_DISABLED=1
unset HF_HUB_CACHE HUGGINGFACE_HUB_CACHE
exec venv-bench/bin/python -IBu -c '
import sys
if sys.version_info[:2] != (3, 12):
    raise SystemExit("EXPECTED THE DEPLOYED PYTHON 3.12")
sys.path.insert(0, ".")
from hpc_setup.context_job import main
main(*sys.argv[1:])
' "$@"
