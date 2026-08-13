#!/usr/bin/env bash
# Purpose: run the main MSAF ablation suite used by the experiment section.
# It trains selected cross-shard variants, then evaluates each variant on the
# configured validation/test protocol so the contribution of spectral branch,
# adaptive fusion, consistency loss, and diversity loss can be compared.
# Note: paths assume the original project layout and may need adjustment before
# running outside the training server.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_ENDPOINT=https://hf-mirror.com

CONFIGS=(
  "configs/ablation/crossshard_msaf_no_spectral.yaml"
  "configs/ablation/crossshard_msaf_no_fusion.yaml"
  "configs/ablation/crossshard_msaf_no_consistency.yaml"
  "configs/ablation/crossshard_msaf_no_diversity.yaml"
)

for cfg in "${CONFIGS[@]}"; do
  echo "==== $cfg train ===="
  python train.py --config "$cfg"
  echo "==== $cfg eval ===="
  python eval.py --config "$cfg" --mode standard
done

echo "==== 收集 ===="
python scripts/make_results_table.py
