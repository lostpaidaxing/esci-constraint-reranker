#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
student=${1:?choose minilm or gte}
slot=${2:-0}
mode=${3:-train}
[[ "$student" == minilm || "$student" == gte ]]
[[ "$mode" == train || "$mode" == smoke ]]
export CUDA_VISIBLE_DEVICES="$slot" HF_HUB_OFFLINE=1 TORCH_COMPILE_DISABLE=1 TOKENIZERS_PARALLELISM=false
root=${ESCI_ROOT:-/data/esci}
py=${PYTHON:-$root/esci-gte-v2-server/.gte-venv/bin/python}
export PYTHONUNBUFFERED=1
mkdir -p "$root/logs/listwise"
exec 9>"$root/logs/listwise/$student-$mode.lock"
flock -n 9 || { echo "Already running $student $mode"; exit 1; }
flags=()
if [[ "$mode" == smoke ]]; then flags+=(--smoke); fi
for beta in 0 .25; do
  "$py" -m esci.listwise "$student" --beta "$beta" --models "$root/models" --data "$root/data/splits" --output "$root" "${flags[@]}" 2>&1 | tee -a "$root/logs/listwise/$student-$mode-$beta.log"
done
