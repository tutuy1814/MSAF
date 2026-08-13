#!/bin/bash
# Purpose: train and evaluate the frozen-MAE MSAF variant.
# This run keeps the MAE semantic backbone setting aligned with RINE/FatFormer
# so the paper can separate the effect of the proposed multi-branch fusion from
# the effect of changing the backbone. After training, it evaluates the
# checkpoint on the main three external benchmarks.
set -e
cd /root/autodl-tmp/AIproject/msaf_fsc_project
export HF_HUB_DISABLE_XET=1
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONUNBUFFERED=1
LOG=/root/autodl-tmp/AIproject/logs
CFG=configs/fusion/msaf_mae_frozen.yaml
CKPT=experiments/main_results/msaf_mae_frozen/best.pth

# Wait for fatformer+rine orchestrator to finish (GPU contention)
while pgrep -f "run_fatformer_rine.sh" > /dev/null; do
    echo "[$(date +%H:%M:%S)] waiting for fatformer+rine..."
    sleep 60
done

echo "[$(date +%H:%M:%S)] === train msaf_mae_frozen ==="
python train.py --config $CFG > $LOG/msaf_mae_frozen.log 2>&1
echo "[$(date +%H:%M:%S)] msaf_mae_frozen train DONE"

echo "[$(date +%H:%M:%S)] === eval msaf_mae_frozen on AIGCDetectBench ==="
python scripts/eval_msaf_on_external.py \
    --config $CFG --checkpoint $CKPT \
    --root data/AIGCDetectBench/AIGCDetectionBenchMark/test \
    --output experiments/main_results/msaf_mae_frozen_on_aigcdetectbench.csv \
    --batch-size 64 --num-workers 4 \
    > $LOG/msaf_mae_frozen_on_aigcdetectbench.log 2>&1

echo "[$(date +%H:%M:%S)] === eval msaf_mae_frozen on CO-SPYBench ==="
python scripts/eval_msaf_on_external.py \
    --config $CFG --checkpoint $CKPT \
    --root data/CO-SPYBench_binary \
    --output experiments/h5_cospy/msaf_mae_frozen_on_cospy.csv \
    --batch-size 64 --num-workers 4 \
    > $LOG/msaf_mae_frozen_on_cospy.log 2>&1

# DFBench depends on download + extraction — handled by dfbench orchestrator which will pick up this ckpt
echo "[$(date +%H:%M:%S)] MSAF-MAE ALL DONE (DFBench eval queued in dfbench orchestrator)"
