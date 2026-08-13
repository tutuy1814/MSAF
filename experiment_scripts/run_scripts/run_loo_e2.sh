#!/usr/bin/env bash
# Purpose: run the leave-one-generator-out E2 pipeline.
# For each held-out generator, the script builds a temporary data layout,
# writes the matching config, trains/evaluates the model, runs K-shot
# calibration, and finally summarizes all held-out cases into the E2 table.
# This supports the paper's unseen-generator generalization discussion.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_ENDPOINT=https://hf-mirror.com

SRC=/root/autodl-tmp/AIproject/msaf_fsc_project/data/GenImage224_pilot_local_noxet/data
LOG=/root/autodl-tmp/AIproject/logs/e2_loo
mkdir -p "$LOG"

# 每个生成器对应的 shard 分布(based on earlier inspection):
# train-0: adm
# train-1: adm+glide
# train-2: glide+midjourney
# train-3: midjourney+sd15
# train-4: sd15+vqdm
# train-5: vqdm+wukong
# train-6: wukong
# test-0: adm+glide
# test-1: glide

# 为简化 pilot,我们只做 5 个 LOO 实验(每次 hold out 一个"中心生成器"):
#   adm   -> hold out shard 0 (also partial in 1 and test-0); train on shard 3,4,5,6
#   mj    -> hold out partial 2,3; train on 0,4,5,6 (含 adm + sd15 + vqdm + wukong)
#   sd15  -> hold out partial 3,4; train on 0,5,6 + partial-skip
#   vqdm  -> hold out partial 4,5; train on 0,3,6
#   wukong-> hold out shard 5,6; train on 0,3,4

# 简化版 LOO 策略(每个生成器至少有一个 shard 做测试):
declare -A HELD_OUT=(
  [adm]="train-00000"
  [midjourney]="train-00002 train-00003"
  [sd15]="train-00003 train-00004"
  [vqdm]="train-00004 train-00005"
  [wukong]="train-00005 train-00006"
)

# 每个 LOO 配置用哪些 shard 做训练(留一后剩下的)
declare -A TRAIN_SHARDS=(
  [adm]="train-00003 train-00004 train-00005 train-00006"
  [midjourney]="train-00000 train-00004 train-00005 train-00006"
  [sd15]="train-00000 train-00005 train-00006"
  [vqdm]="train-00000 train-00003 train-00006"
  [wukong]="train-00000 train-00003 train-00004"
)

# 每个 LOO 的测试 shard(含 hold-out 生成器)
declare -A TEST_SHARDS=(
  [adm]="test-00000"            # adm+glide
  [midjourney]="train-00002"    # mj+glide 挪用作 test(当作 held-out unseen)
  [sd15]="train-00003"
  [vqdm]="train-00004"
  [wukong]="train-00005"
)

for gen in adm midjourney sd15 vqdm wukong; do
  echo "=============================="
  echo "=== LOO: held-out = $gen ==="
  echo "=============================="
  root=/root/autodl-tmp/AIproject/msaf_fsc_project/data/GenImage224_loo_${gen}
  mkdir -p "$root/data"
  rm -f "$root/data/"*.parquet 2>/dev/null || true

  # train symlinks
  i=0
  for s in ${TRAIN_SHARDS[$gen]}; do
    ln -sf "$SRC/${s}-of-00007.parquet" "$root/data/train-$(printf '%05d' $i)-of-$(printf '%05d' $(echo ${TRAIN_SHARDS[$gen]} | wc -w)).parquet"
    i=$((i+1))
  done
  # val + test(都用 TEST_SHARDS 的第一个,只是 slice 不同)
  test_s=$(echo ${TEST_SHARDS[$gen]} | awk '{print $1}')
  # 判断 test_s 是 test-XXX 还是 train-XXX
  if [[ "$test_s" == test-* ]]; then
    test_path="$SRC/${test_s}-of-00017.parquet"
  else
    test_path="$SRC/${test_s}-of-00007.parquet"
  fi
  ln -sf "$test_path" "$root/data/val-00000-of-00001.parquet"
  ln -sf "$test_path" "$root/data/test-00000-of-00001.parquet"

  ls -la "$root/data/"

  # 写 yaml
  cfg=/root/autodl-tmp/AIproject/msaf_fsc_project/configs/baseline/loo_${gen}_baseline.yaml
  out=/root/autodl-tmp/AIproject/logs/loo_${gen}
  cat > "$cfg" <<EOF
experiment:
  name: loo_${gen}_baseline
  output_dir: ${out}
  seed: 42
data:
  format: hf_parquet
  hf_root: ${root}
  hf_shuffle_seed: 42
  hf_splits: {train: train, val: val, test: test}
  hf_slice:
    train: {start: 0, count: 48000}
    val: {start: 0, count: 3000}
    test: {start: 3000, count: 5000}
  image_size: 224
  num_workers: 4
model:
  name: baseline_detector
  semantic_backbone: resnet18
  semantic_pretrained: true
  branch_dim: 128
  multi_scale_patch_sizes: [64, 128]
  topk_rich: 2
  topk_poor: 2
  checkpoint: ${out}/best.pth
train: {epochs: 2, batch_size: 32, lr: 0.0001, weight_decay: 0.0001}
loss: {pos_weight: auto}
eval: {threshold: 0.5, save_logits: true}
EOF

  # 训练 + 评测 + few-shot 校准
  python train.py --config "$cfg" 2>&1 | tee "$LOG/${gen}_train.log" | tail -2
  python eval.py --config "$cfg" --mode standard 2>&1 | tee "$LOG/${gen}_eval.log" | tail -2
  python scripts/eval_fewshot_logit.py --predictions "${out}/predictions.csv" \
      --output "experiments/loo_${gen}_fewshot.md" --ks 0 16 32 64 --seeds 0 1 2 --no-per-generator \
      2>&1 | tee "$LOG/${gen}_fewshot.log" | tail -2
done

echo "==== 汇总结果 ===="
python scripts/make_results_table.py
