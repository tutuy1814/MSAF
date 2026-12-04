# MSAF: Code Release

This repository contains the code release for the paper on robust
AI-generated image detection with multi-scale adaptive fusion and few-shot
calibration.

## Revision Supplement

The additive [`revision/`](revision/README.md) directory contains the revision
reference implementation of the three branch heads, adaptive gate, training
objective, and few-shot calibrators, plus synthetic smoke tests and snapshot
plotting scripts. See its README for input contracts, installation, and tests.

The original `method/`, `experiment_scripts/`, and `figure_scripts/` workflows
are retained unchanged. The supplement has a separate API: it is not wired into
the original training entry points, and legacy checkpoint compatibility has
not been established. Its smoke tests do not reproduce the paper's benchmark
results; its plots use embedded summary arrays rather than raw predictions.

## Contents

```text
method/
  Core implementation of the proposed detector and calibration method.
  Main entries: train.py, eval.py, src/, configs/.

experiment_scripts/
  Scripts for training orchestration, external benchmark evaluation,
  robustness testing, few-shot calibration, significance tests, and result
  summarization.

  data_preparation/  Dataset split and smoke-test data utilities.
  run_scripts/       Training and large experiment orchestration scripts.
  evaluation/        Benchmark, robustness, and few-shot evaluation scripts.
  result_summary/    Table, significance, and efficiency summary scripts.

figure_scripts/
  Scripts used to generate architecture diagrams and paper result figures.

revision/
  Revision reference modules, implementation notes, tests, and plotting scripts.
```

## What Is Included

- MSAF detector implementation.
- Semantic, local, and spectral branches.
- Quality-aware adaptive fusion module.
- Few-shot calibration utilities.
- Dataset adapters for manifest, folder, and parquet-style inputs.
- Training and evaluation entry points.
- Experiment scripts for main results, ablations, robustness, calibration, and
  result aggregation.
- Figure-generation scripts for manuscript plots.

## What Is Not Included

Large or third-party resources are intentionally excluded from this release:

- Training and test datasets.
- Pretrained checkpoints and model weights.
- Generated experiment folders, logs, and prediction CSV files.
- Full third-party baseline repositories such as AIDE.
- Internal reports, manuscript drafts, and archived temporary scripts.

Please download datasets, pretrained backbones, and third-party baseline code
from their official sources and update paths in the configuration files before
running large experiments.

## Environment

The core project is under `method/`. Install dependencies with the project
metadata there:

```bash
cd method
pip install -e .
```

The implementation uses PyTorch, torchvision, timm, scikit-learn, pandas,
matplotlib, and related scientific Python packages. GPU execution is strongly
recommended for full experiments.

## Data Format

Two common input formats are supported.

Folder-style benchmarks:

```text
dataset_root/
  generator_name/
    0_real/
      image_001.png
    1_fake/
      image_002.png
```

Manifest-style splits:

```csv
path,label,generator
/path/to/image_001.png,0,real_source
/path/to/image_002.png,1,generator_name
```

Labels follow the binary convention used in the paper:

- `0`: real image
- `1`: AI-generated or fake image

## Basic Usage

Train a configured model:

```bash
cd method
python train.py --config configs/fusion/msaf.yaml
```

Evaluate a trained checkpoint:

```bash
cd method
python eval.py --config configs/fusion/msaf.yaml --mode standard
```

Run external benchmark evaluation:

```bash
python ../experiment_scripts/evaluation/eval_msaf_on_external.py \
  --config configs/fusion/msaf.yaml \
  --checkpoint experiments/main_results/msaf/best.pth \
  --root /path/to/benchmark/root \
  --output experiments/main_results/msaf_on_benchmark.csv
```

Generate manuscript figures after result CSVs are available:

```bash
python ../figure_scripts/redo_all_figures.py
```

## Reproduction Notes

Some experiment scripts were originally used on a server environment and may
contain absolute paths such as `/root/autodl-tmp/...`. Before running them in a
new environment, replace those paths with your local project, dataset, and
output directories.

For reviewer reproduction, the recommended order is:

1. Prepare datasets in either folder or manifest format.
2. Update YAML configuration files under `method/configs/`.
3. Train the selected model with `method/train.py`.
4. Evaluate checkpoints with `method/eval.py` or scripts under
   `experiment_scripts/evaluation/`.
5. Run calibration, robustness, and summary scripts as needed.
6. Regenerate figures using `figure_scripts/`.

## Third-Party Baselines

This release does not redistribute full third-party baseline repositories.
When comparing with methods such as AIDE, use the official implementation and
document the exact checkpoint, preprocessing, and evaluation protocol. The
scripts in this release are intended to help align output CSV formats and
summary metrics for fair comparison.
