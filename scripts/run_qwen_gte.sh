#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TORCH_COMPILE_DISABLE=1
root=${ESCI_ROOT:-/data/esci}
py=${PYTHON:-$root/esci-gte-v2-server/.gte-venv/bin/python}
mode=${1:?choose teacher-valid, teacher-train, ce, ce_kd, lambda or lambda_kd}
export CUDA_VISIBLE_DEVICES=${2:-0}
mkdir -p "$root/logs/qwen_gte"
case "$mode" in
  teacher-valid|teacher-train)
    if [[ -z "${QWEN_MODEL:-}" ]]; then
      shopt -s nullglob nocaseglob
      dirs=("$(dirname "$root")"/*qwen*reranker*4b*)
      [[ ${#dirs[@]} == 1 ]] || { echo 'Set QWEN_MODEL to the directory containing config.json'; exit 2; }
      QWEN_MODEL=${dirs[0]}
      if [[ -f "$QWEN_MODEL/snapshots/master/config.json" ]]; then QWEN_MODEL="$QWEN_MODEL/snapshots/master"; fi
    fi
    cmd=("$py" qwen_esci_score.py "${mode#teacher-}" "$QWEN_MODEL" --root "$root")
    ;;
  ce|lambda|ce_kd|lambda_kd)
    beta=0
    if [[ "$mode" == *_kd ]]; then beta=.25; fi
    cmd=("$py" -m esci.listwise gte --qwen-arm "$mode" --beta "$beta" --kit "$root/listwise-v1" --output "$root" --models "$root/models" --data "$root/data/splits")
    ;;
  *) exit 2;;
esac
exec 9>"$root/logs/qwen_gte/$mode.lock"
flock -n 9 || exit 3
"${cmd[@]}" 2>&1 | tee -a "$root/logs/qwen_gte/$mode.log"

