#!/usr/bin/env bash
set -euo pipefail
# Keep the two training processes independent of the shared filesystem compiler cache.
export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1
cd "$(dirname "$0")/.."
mkdir -p logs/es_evidence/{joint,control}
exec 9>logs/es_evidence/launcher.lock
flock -n 9 || { echo "Another training launcher is active."; exit 1; }
python -u -m esci.evidence_rank anchor
gpu_count=$(python -c 'import torch; print(torch.cuda.device_count())')
run_arm() {
  CUDA_VISIBLE_DEVICES="$1" python -u -m esci.evidence_rank "$2" >>"logs/es_evidence/$2/console.log" 2>&1
}
IFS=',' read -ra visible <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
if (( gpu_count >= 2 )); then
  run_arm "${visible[0]}" joint & joint_pid=$!
  run_arm "${visible[1]}" control & control_pid=$!
  failed=0
  wait "$joint_pid" || failed=1
  wait "$control_pid" || failed=1
  (( failed == 0 )) || exit 1
else
  run_arm "${visible[0]}" joint
  run_arm "${visible[0]}" control
fi
python -m scripts.compare_es_evidence
echo "Finished: results/runs/es_evidence/comparison.json"
