#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
STAGE="${1:?Usage: bash scripts/train.sh <saf|tacwam> <num_gpus> [hydra_overrides...]}"
NUM_GPUS="${2:?Specify the number of GPUs (1 for a single-process run)}"
shift 2
case "${STAGE}" in saf|tacwam) ;; *) echo "Unknown stage: ${STAGE}" >&2; exit 1 ;; esac
if ! [[ "${NUM_GPUS}" =~ ^[1-9][0-9]*$ ]]; then echo "num_gpus must be positive" >&2; exit 1; fi
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON_BIN="${TACWAM_PYTHON:-python}"
if (( NUM_GPUS == 1 )); then
  exec "${PYTHON_BIN}" scripts/train.py "--config-name=train_${STAGE}" "$@"
fi
exec "${PYTHON_BIN}" -m accelerate.commands.launch \
  --config_file configs/distributed/zero1.yaml --num_processes "${NUM_GPUS}" \
  scripts/train.py "--config-name=train_${STAGE}" "$@"
