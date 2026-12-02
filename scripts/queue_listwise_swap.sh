#!/usr/bin/env bash
set -euo pipefail
cd /data/esci/listwise-v1
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TORCH_COMPILE_DISABLE=1
export TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=3
root=/data/esci
py="$root/esci-gte-v2-server/.gte-venv/bin/python"
exp=listwise_swap_minilm
exec 9>"$root/logs/$exp/queue.lock"
flock -n 9 || exit 0
if [[ ! -s "$root/data/$exp/ready.json" ]]; then
  echo "$(date -Is) preparing token cache on CPU"
  CUDA_VISIBLE_DEVICES="" "$py" -u "$root/scripts/$exp.py" prepare
fi
echo "$(date -Is) ready; waiting for both MiniLM arms and final latency measurement"
while ! grep -Fq 'Final solo-on-GPU latency and paired comparison saved' "$root/logs/listwise/minilm-overlap-schedule.log"; do
  sleep 10
done
for arm in minilm_ce minilm_ce_kl; do test -s "$root/results/listwise/$arm/completion.json"; done
echo "$(date -Is) starting matched continuations on GPU 0"
"$py" -u "$root/scripts/$exp.py" train
echo "$(date -Is) completed"
