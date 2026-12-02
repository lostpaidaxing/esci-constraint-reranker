#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
mode=${1:-help}
py=${PYTHON:-python3}
if [[ -z ${PYTHON:-} && -x .gte-venv/bin/python ]]; then py=.gte-venv/bin/python; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_COMPILE_DISABLE=1
export TORCHINDUCTOR_CACHE_DIR="$PWD/.cache/torchinductor"

case "$mode" in
  setup)
    "$py" scripts/verify_bundle.py
    "$py" -c 'import torch; print("PyTorch", torch.__version__, "CUDA build", torch.version.cuda); assert torch.version.cuda, "Choose a CUDA PyTorch image"'
    if [[ ! -x .gte-venv/bin/python ]]; then
      "$py" -m venv --system-site-packages .gte-venv
    fi
    .gte-venv/bin/python -m pip install -r requirements-cloud-gte.txt
    .gte-venv/bin/python -c 'from esci.model import Ranker; from transformers import ModernBertForSequenceClassification; import pyarrow, yaml'
    exit ;;
  smoke|valid|test|train-ordinary|train-10|train-50) ;;
  *) echo 'Usage: bash scripts/cloud_gte.sh setup|smoke|valid|test|train-ordinary|train-10|train-50'; exit 2 ;;
esac

"$py" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA GPU with BF16 required"; print(torch.cuda.get_device_name(0), torch.__version__, torch.version.cuda)'
case "$mode" in
  train-ordinary) config=configs/v2_gte_ordinary_3060.yaml ;;
  train-10) config=runs/v2_gte_self/hard10.yaml ;;
  train-50) config=runs/v2_gte_self/hard50.yaml ;;
esac
if [[ "$mode" == train-* ]]; then
  exec "$py" -u -m esci.train --config "$config" --output "runs/cloud_gte/$mode"
fi

split=valid
flags=()
case "$mode" in
  smoke) flags=(--max-queries 2) ;;
  test) split=test; flags=(--allow-test) ;;
esac
runs_dir=runs
if [[ -d results/runs ]]; then runs_dir=results/runs; fi
out="$runs_dir/cloud_gte/$mode"
mkdir -p "$out"
score() {
  local name=$1 model=$2 attempt
  if [[ -d "$out/$name" ]]; then return; fi
  attempt=$(mktemp -d "$out/.$name.XXXXXX")
  "$py" -u -m esci.score --model "$model" --split "$split" "${flags[@]}" \
    --precision bf16 --batch-size 16 --max-length 256 --output "$attempt/predictions.parquet"
  mv -T -- "$attempt" "$out/$name"
}
score base models/gte-reranker-modernbert-base
score tuned runs/v2_gte_ordinary_seed42/best
"$py" scripts/summarize_cloud_gte.py "$mode"
nvidia-smi > "$out/gpu.txt"
"$py" -m pip freeze > "$out/environment.txt"
archive=$(mktemp "$out/results.XXXXXX")
tar -czf "$archive" -C "$out" report.json gpu.txt environment.txt base tuned
mv -f -- "$archive" "$out/results.tar.gz"
echo "Download $out/results.tar.gz"
