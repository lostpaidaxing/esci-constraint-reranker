#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export ESCI_LENGTH=${ESCI_LENGTH:-512}
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
run="ranknet50_evidence_${ESCI_LENGTH}"
logs="logs/$run"
mkdir -p "$logs"
exec 9>"/tmp/${run}-$(stat -c %i .).lock"
flock -n 9 || { echo "A launcher for this directory is already running."; exit 1; }
py=${PYTHON:-/data/esci/esci-gte-v2-server/.gte-venv/bin/python}
if [[ ! -x "$py" ]]; then py=$(command -v python || command -v python3); fi
sha256sum --quiet -c SHA256SUMS
gpu_count=$("$py" -c 'import torch; print(torch.cuda.device_count())')
(( gpu_count >= 1 )) || { echo "No visible CUDA GPU"; exit 1; }
IFS=',' read -ra cards <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
launch() {
  CUDA_VISIBLE_DEVICES="$1" "$py" -u -m esci.ranknet_evidence "$2" >>"$logs/$2.log" 2>&1
}
pair() {
  if (( gpu_count >= 2 )); then
    launch "${cards[0]}" "$1" & a=$!
    launch "${cards[1]}" "$2" & b=$!
    failed=0
    wait "$a" || failed=1
    wait "$b" || failed=1
    (( failed == 0 ))
  else
    launch "${cards[0]}" "$1"
    launch "${cards[0]}" "$2"
  fi
}
pair reference-train reference-valid
mkdir -p "results/runs/$run"

pair joint ranknet
"$py" -m esci.ranknet_evidence compare
CUDA_VISIBLE_DEVICES="${cards[0]}" "$py" -u -m scripts.benchmark_ranknet_evidence >"$logs/latency.log" 2>&1
"$py" -m scripts.report_ranknet_evidence
echo "Complete: results/runs/$run/{comparison.json,latency.json}."
