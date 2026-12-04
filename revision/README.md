# MSAF Revision Reference Implementation

Reference modules supplied for the revised manuscript, "Multi-Scale Adaptive
Fusion and Few-Shot Calibration for Synthetic Image Detection."

This is an **additive reference supplement**, not a replacement for `../method/`.
The two implementations have different APIs. No automatic integration with the
original training pipeline or compatibility with its checkpoints is claimed.

## Contents and Scope

| File | Purpose |
| --- | --- |
| `msaf/model.py` | Semantic residual pooling, local and frequency branches, and adaptive logit fusion |
| `msaf/losses.py` | Classification, decision consistency, and projected-feature diversity losses |
| `msaf/fsc.py` | FSC, temperature scaling, temperature+bias, unconstrained logistic calibration, and calibration metrics |
| `scripts/verify_pipeline.py` | Synthetic forward/backward and support/query smoke check |
| `scripts/generate_figs.py` | Seven PNG plots from embedded summary arrays, not new experiments |
| `tests/test_reference.py` | CPU unit tests for shapes, gradients, statistics, and calibrators |
| `IMPLEMENTATION_NOTES.md` | Exact implementation behavior and limitations that affect reproduction |

**Not included here:** a pretrained MAE model or CLS-token extraction pipeline,
checkpoints, datasets, a full training runner, the ten-variant ablation runner,
multi-seed benchmark outputs, raw predictions, bootstrap tests, or latency
measurements. The plotting script contains an Isotonic curve, but this supplement
does not implement an isotonic calibrator. Existing experiment scripts elsewhere
in the repository are separate workflows, not automatically connected to these
new reference modules.

## Installation and Checks

Use a separate Python 3.10+ environment. From the **repository root**:

```bash
python -m pip install -r revision/requirements.txt
python -m unittest discover -s revision/tests -v
python revision/scripts/verify_pipeline.py --device cpu
python revision/scripts/generate_figs.py --output-dir revision/outputs/figures
```

For a CUDA-enabled PyTorch installation, the smoke check also accepts
`--device cuda`; `auto` selects CUDA when available. Use `--help` for options.
The tests require no downloaded data or weights. Their synthetic calibration
scores and randomly initialized gate weights are not manuscript results.
See [release validation](VALIDATION.md) for the tested environment and scope.

Plotting overwrites the seven named PNGs in the chosen output directory. The
default is `revision/outputs/figures`, independent of the working directory.
The supplied arrays, confidence-interval widths, and significance labels are
rendered as provided, not recomputed or independently verified. Validate them
against raw experiment outputs before using the figures as scientific evidence.

## Detector Input Contract

Import `msaf` with this directory on `PYTHONPATH`, or run from `revision/`.
`MSAFDetector.forward` expects tensors on the same device:

- `x_norm`: normalized RGB, shape `(B, 3, 224, 224)`, for the local branch.
- `x_gray_unnorm`: grayscale in `[0, 1]`, shape `(B, 1, 224, 224)`, for FFT and
  quality-statistic computation. Derive it before channel normalization.
- `cls_tokens`: ordered CLS tensors `(B, 768)` from the same images and an
  externally configured MAE encoder. At least `M + 1` states are needed for `M`
  adjacent residuals; default `M=4` uses the last five states.
- `native_hw`: `(B, 2)` pre-resize `(height, width)` values. Omitting it uses
  the input tensor dimensions and makes the resolution feature constant for
  uniformly resized images.

The returned dictionary includes `logit`, `prob`, `branch_logits`,
`branch_probs`, `alpha`, `q_stats`, `h_sem`, `h_loc`, and `h_spec`.
Branch order is semantic/local/frequency. Labels are `0=real`, `1=fake`.
The MAE extractor, its preprocessing, freezing, and evaluation mode must be
configured by the caller; `MSAFDetector` does not load or run one internally.

## Loss and Optimizer

`MSAFLoss` owns trainable projection layers. Include them in the optimizer and
save its state along with the detector. For example, after preparing real
inputs and targets:

```python
from itertools import chain
import torch
from msaf import MSAFDetector, MSAFLoss

model = MSAFDetector()
criterion = MSAFLoss()
optimizer = torch.optim.AdamW(
    chain(model.parameters(), criterion.parameters()), lr=3e-4
)
# outputs = model(x_norm, x_gray_unnorm, cls_tokens, native_hw)
# optimizer.zero_grad()
# criterion(outputs, targets)["loss"].backward()
# optimizer.step()
```

This illustrates parameter ownership, not a complete training recipe or a
validated hyperparameter configuration. Before training on real data, resolve
the quality-normalization issue described in the implementation notes.

## Calibration Protocol

`FewShotCalibrator.fit(z_support, y_support, k_per_class=K)` fits on labelled
support logits only. For balanced support, `K` means **K real and K fake**
samples, for `2K` samples total; it is not the total support size.
Call `predict_proba(z_query)` on disjoint query logits. The detector is not
retrained by these calibrators.

The smoke example excludes the entire maximum support pool from one fixed
query set, then uses nested support prefixes for `K=1,5,10,20`. All calibrators
share the same support/query split. It uses one synthetic draw; it does not
implement the manuscript's repeated-draw statistical evaluation.

All calibrators fit on CPU with full-batch Adam (default 300 steps, learning
rate 0.1). FSC fits `(z-b)/T` with clamped positive temperature, then interpolates
the fitted and prototype parameters. This implementation has no L2 penalty,
class-prior correction, or convergence guarantee. It expects nonempty finite
one-dimensional logits and matching binary labels. See
[implementation notes](IMPLEMENTATION_NOTES.md) before using it for experiments.
