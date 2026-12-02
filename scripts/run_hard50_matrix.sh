#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/hard50_matrix
exec 8>/tmp/esci-hard50-matrix.lock
flock -n 8 || exit 1
if [[ -n "${1:-}" ]]; then
  while [[ -r /proc/$1/cmdline ]] && grep -aq 'run_ranknet_evidence.sh' /proc/$1/cmdline; do sleep 15; done
fi
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
py=/data/esci/esci-gte-v2-server/.gte-venv/bin/python
ESCI_LENGTH=512 "$py" -u -m esci.ranknet_evidence ranknet_hard50 >logs/hard50_matrix/ranknet512.log 2>&1
export ESCI_LENGTH=256
for arm in reference-train reference-valid joint; do
  "$py" -u -m esci.ranknet_evidence "$arm" >>logs/hard50_matrix/joint256.log 2>&1
done
"$py" -u -m scripts.hard50_matrix
