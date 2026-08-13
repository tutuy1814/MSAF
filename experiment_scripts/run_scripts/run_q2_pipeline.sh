#!/bin/bash
# Purpose: assemble the strengthened submission experiment package.
# This pipeline runs post-hoc calibration, robustness testing, statistical
# significance analysis, efficiency profiling, and final summary-table creation
# after the main prediction CSVs are already available. It is a reporting and
# verification pipeline rather than a model-training script.
set -euo pipefail

cd /root/autodl-tmp/AIproject/msaf_fsc_project
export HF_HUB_DISABLE_XET=1
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONUNBUFFERED=1

LOG=/root/autodl-tmp/AIproject/logs
mkdir -p "$LOG" experiments/calibration experiments/robustness experiments/summary experiments/legacy_genimage

echo "[$(date -u +%H:%M:%S)] standard few-shot calibration (mean±std over seeds, primary metrics = ECE-binary/Brier)"
python scripts/eval_fewshot_logit.py \
  --predictions experiments/main_results/aide_on_aigcdetectbench_predictions.csv \
  --output experiments/calibration/fewshot_aide_aigcdetectbench_q2.md \
  --ks 0 1 5 10 20 --seeds 0 1 2 \
  > "$LOG/fewshot_aide_q2.log" 2>&1

python scripts/eval_fewshot_logit.py \
  --predictions experiments/main_results/msaf_on_aigcdetectbench_predictions.csv \
  --output experiments/calibration/fewshot_msaf_aigcdetectbench_q2.md \
  --ks 0 1 5 10 20 --seeds 0 1 2 \
  > "$LOG/fewshot_msaf_q2.log" 2>&1

python scripts/eval_fewshot_logit.py \
  --predictions experiments/main_results/msaf_on_aigcdetectbench_predictions.csv \
  --output experiments/calibration/fewshot_msaf_aigcdetectbench_q2.md \
  --ks 0 1 5 10 20 --seeds 0 1 2 \
  > "$LOG/fewshot_msaf_q2.log" 2>&1

python scripts/make_fewshot_compare_table.py \
  --aide-md experiments/calibration/fewshot_aide_aigcdetectbench_q2.md \
  --msaf-md experiments/calibration/fewshot_msaf_aigcdetectbench_q2.md \
  --rine-md experiments/calibration/fewshot_msaf_aigcdetectbench_q2.md \
  --ks 0 1 5 10 20 \
  --output experiments/summary/fewshot_compare_aigcdetectbench_q2.md \
  > "$LOG/fewshot_compare_q2.log" 2>&1

echo "[$(date -u +%H:%M:%S)] robustness matrix"
python scripts/eval_robustness_aide_scale.py \
  --root data/AIGCDetectBench/AIGCDetectionBenchMark/test \
  --output experiments/robustness/q2_robustness.csv \
  --max-per-class 100 --batch-size 32 --num-workers 4 \
  --model-spec "AIDE::aide::/root/autodl-tmp/AIproject/msaf_fsc_project/experiments/baseline_repro/aide_e0_full/checkpoint-best.pth" \
  --model-spec "MSAF full::config::configs/fusion/msaf_full_aide_scale.yaml::experiments/main_results/msaf_full_aide_scale/best.pth" \
  --model-spec "MSAF::config::configs/fusion/msaf.yaml::experiments/main_results/msaf/best.pth" \
  --model-spec "UnivFD-CLIP::config::configs/baseline/univfd_clip.yaml::experiments/baseline/aide_scale_univfd_clip/best.pth" \
  --model-spec "RINE::config::configs/baseline/rine.yaml::experiments/baseline/aide_scale_rine/best.pth" \
  > "$LOG/robustness_q2.log" 2>&1

echo "[$(date -u +%H:%M:%S)] summary and significance"
python scripts/significance_test.py > "$LOG/significance_q2.log" 2>&1
python scripts/compute_model_efficiency.py > "$LOG/efficiency_q2.log" 2>&1
python scripts/summarize_aide_scale_results.py > "$LOG/summarize_q2.log" 2>&1
python scripts/build_q2_ready_tables.py > "$LOG/build_q2_ready_tables.log" 2>&1

echo "[$(date -u +%H:%M:%S)] archive legacy genimage markdowns"
for f in \
  experiments/results_summary.md \
  experiments/per_generator_valshard.md \
  experiments/per_generator_crossshard.md \
  experiments/per_generator_crossshard_msaf.md \
  experiments/fewshot_calibration_crossshard_baseline.md \
  experiments/fewshot_calibration_crossshard_msaf.md \
  experiments/robustness_crossshard_baseline.md \
  experiments/fewshot_crossgen_baseline.md
do
  if [ -f "$f" ]; then
    mv "$f" experiments/legacy_genimage/
  fi
done

echo "[$(date -u +%H:%M:%S)] Q2 pipeline done"
