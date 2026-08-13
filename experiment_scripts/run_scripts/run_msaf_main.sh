#!/bin/bash
# Purpose: train the final MSAF model and run external evaluations.
# The model combines the frozen-MAE semantic branch with MSAF local, spectral,
# and adaptive-fusion components. The resulting checkpoint is evaluated on
# AIGCDetectBench, CO-SPYBench, and DFBench, producing the core CSV files used
# by the paper's main result tables and plots.
set -e
cd /root/autodl-tmp/AIproject/msaf_fsc_project
export HF_HUB_DISABLE_XET=1
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONUNBUFFERED=1
LOG=/root/autodl-tmp/AIproject/logs
CFG=configs/fusion/msaf.yaml
CKPT=experiments/main_results/msaf/best.pth

echo "[$(date +%H:%M:%S)] === train msaf ==="
python train.py --config $CFG > $LOG/msaf.log 2>&1
echo "[$(date +%H:%M:%S)] train DONE"

for name in aigcdetectbench cospy dfbench; do
    case $name in
        aigcdetectbench) ROOT=data/AIGCDetectBench/AIGCDetectionBenchMark/test; OUT=experiments/main_results/msaf_on_aigcdetectbench.csv ;;
        cospy) ROOT=data/CO-SPYBench_binary; OUT=experiments/h5_cospy/msaf_on_cospy.csv ;;
        dfbench) ROOT=data/DFBench_binary; OUT=experiments/dfbench/msaf_on_dfbench.csv ;;
    esac
    echo "[$(date +%H:%M:%S)] === eval on $name ==="
    python scripts/eval_msaf_on_external.py \
        --config $CFG --checkpoint $CKPT \
        --root $ROOT --output $OUT \
        --batch-size 64 --num-workers 4 \
        > $LOG/msaf_on_$name.log 2>&1
    echo "[$(date +%H:%M:%S)] $name DONE"
done

python scripts/summarize_aide_scale_results.py > $LOG/summary_msaf.log 2>&1
echo "[$(date +%H:%M:%S)] ALL DONE"
