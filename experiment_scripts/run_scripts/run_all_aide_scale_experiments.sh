#!/bin/bash
# Purpose: orchestrate the AIDE-scale fair-comparison experiment batch.
# The script waits for the full MSAF run, then executes selected ablations,
# additional baselines, and cross-benchmark evaluations in a fixed order.
# It is intended for reproducing the paper's large comparison table after the
# main checkpoint is available on the original server layout.
set -e
cd /root/autodl-tmp/AIproject/msaf_fsc_project
export HF_HUB_DISABLE_XET=1
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONUNBUFFERED=1

LOG=/root/autodl-tmp/AIproject/logs

# === 1. 等 MSAF full 训完 ===
while pgrep -f "train.py --config configs/fusion/msaf_full_aide_scale.yaml" > /dev/null; do
    echo "[$(date +%H:%M:%S)] waiting for msaf_full_aide_scale to finish..."
    sleep 120
done
echo "[$(date +%H:%M:%S)] msaf_full_aide_scale DONE"

# === 2. MSAF on AIGCDetectBench (用 best.pth 跑 cross-bench eval) ===
echo "[$(date +%H:%M:%S)] === eval MSAF on AIGCDetectBench ==="
python scripts/eval_msaf_on_external.py \
    --config configs/fusion/msaf_full_aide_scale.yaml \
    --checkpoint experiments/main_results/msaf_full_aide_scale/best.pth \
    --root data/AIGCDetectBench/AIGCDetectionBenchMark/test \
    --output experiments/main_results/msaf_on_aigcdetectbench.csv \
    --batch-size 64 --num-workers 4 \
    > $LOG/msaf_on_aigcdetectbench.log 2>&1
echo "[$(date +%H:%M:%S)] msaf_on_aigcdetectbench DONE"

# === 3. Ablation: baseline (semantic+local, no spectral, no fusion) ===
echo "[$(date +%H:%M:%S)] === train aide_scale_baseline ==="
python train.py --config configs/ablation/aide_scale_baseline.yaml \
    > $LOG/aide_scale_baseline.log 2>&1
echo "[$(date +%H:%M:%S)] aide_scale_baseline DONE"

# === 4. Ablation: no_spectral (semantic+local+fusion, no spectral) ===
echo "[$(date +%H:%M:%S)] === train aide_scale_no_spectral ==="
python train.py --config configs/ablation/aide_scale_no_spectral.yaml \
    > $LOG/aide_scale_no_spectral.log 2>&1
echo "[$(date +%H:%M:%S)] aide_scale_no_spectral DONE"

# === 5. Ablation: no_adaptive (semantic+local+spectral, static fusion) ===
echo "[$(date +%H:%M:%S)] === train aide_scale_no_adaptive ==="
python train.py --config configs/ablation/aide_scale_no_adaptive.yaml \
    > $LOG/aide_scale_no_adaptive.log 2>&1
echo "[$(date +%H:%M:%S)] aide_scale_no_adaptive DONE"

# === 6. Naive ResNet50 baseline(第三对比方法) ===
echo "[$(date +%H:%M:%S)] === train aide_scale_naive_resnet50 ==="
python train.py --config configs/baseline/aide_scale_naive_resnet50.yaml \
    > $LOG/aide_scale_naive_resnet50.log 2>&1
echo "[$(date +%H:%M:%S)] aide_scale_naive_resnet50 DONE"

# === 7. 跨 bench eval 这三个 ablation/baseline 在 AIGCDetectBench 上 ===
for exp in aide_scale_baseline aide_scale_no_spectral aide_scale_no_adaptive aide_scale_naive_resnet50; do
    if [ "$exp" == "aide_scale_baseline" ]; then
        cfg=configs/ablation/aide_scale_baseline.yaml
        ckpt=experiments/ablation/aide_scale_baseline/best.pth
    elif [ "$exp" == "aide_scale_no_spectral" ]; then
        cfg=configs/ablation/aide_scale_no_spectral.yaml
        ckpt=experiments/ablation/aide_scale_no_spectral/best.pth
    elif [ "$exp" == "aide_scale_no_adaptive" ]; then
        cfg=configs/ablation/aide_scale_no_adaptive.yaml
        ckpt=experiments/ablation/aide_scale_no_adaptive/best.pth
    else
        cfg=configs/baseline/aide_scale_naive_resnet50.yaml
        ckpt=experiments/baseline/aide_scale_naive_resnet50/best.pth
    fi
    echo "[$(date +%H:%M:%S)] === eval $exp on AIGCDetectBench ==="
    python scripts/eval_msaf_on_external.py \
        --config $cfg --checkpoint $ckpt \
        --root data/AIGCDetectBench/AIGCDetectionBenchMark/test \
        --output experiments/cross_bench/${exp}_on_aigcdetectbench.csv \
        --batch-size 64 --num-workers 4 \
        > $LOG/${exp}_on_aigcdetectbench.log 2>&1
done

# === 8. 重跑 AIDE on AIGCDetectBench 以拿到 predictions.csv ===
echo "[$(date +%H:%M:%S)] === re-eval AIDE on AIGCDetectBench (for predictions) ==="
python scripts/eval_aide_on_external.py \
    --root data/AIGCDetectBench/AIGCDetectionBenchMark/test \
    --output experiments/main_results/aide_on_aigcdetectbench.csv \
    --batch-size 32 --num-workers 4 \
    > $LOG/aide_on_aigcdetectbench_v2.log 2>&1

# === 9. Few-shot calibration: AIDE + MSAF on AIGCDetectBench predictions ===
mkdir -p experiments/calibration
echo "[$(date +%H:%M:%S)] === few-shot calibration on AIDE preds ==="
python scripts/eval_fewshot_logit.py \
    --predictions experiments/main_results/aide_on_aigcdetectbench_predictions.csv \
    --output experiments/calibration/fewshot_aide_aigcdetectbench.md \
    --ks 0 16 32 64 128 --seeds 0 1 2 \
    > $LOG/fewshot_aide.log 2>&1
echo "[$(date +%H:%M:%S)] === few-shot calibration on MSAF preds ==="
python scripts/eval_fewshot_logit.py \
    --predictions experiments/main_results/msaf_on_aigcdetectbench_predictions.csv \
    --output experiments/calibration/fewshot_msaf_aigcdetectbench.md \
    --ks 0 16 32 64 128 --seeds 0 1 2 \
    > $LOG/fewshot_msaf.log 2>&1

# === 10. 鲁棒性评测 ===
echo "[$(date +%H:%M:%S)] === robustness AIDE+MSAF on AIGCDetectBench subset ==="
python scripts/eval_robustness_aide_scale.py \
    --root data/AIGCDetectBench/AIGCDetectionBenchMark/test \
    --output experiments/robustness/aide_msaf_robustness.csv \
    --max-per-class 100 --batch-size 32 --num-workers 4 \
    > $LOG/robustness.log 2>&1

echo "[$(date +%H:%M:%S)] ALL DONE"
