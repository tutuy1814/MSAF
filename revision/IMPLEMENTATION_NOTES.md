# Implementation Notes

These notes describe the supplied reference code as implemented. They do not
assert that the supplied files reproduce every manuscript experiment. Packaging
changes preserve the model, loss, and calibration calculations and the plot
arrays; comments, executable checks, and output-path handling are added.

## Semantic Branch

`RINESemanticBranch` is a MAE-token residual pooling head, not the original
CLIP-based RINE release. No encoder is loaded or called inside its
`forward_from_cls_tokens` method. An optional `backbone` argument merely
registers and freezes its parameters; the caller still owns extraction and
evaluation-mode handling. `MSAFDetector` instantiates this branch without a
backbone.

For `M` residuals the method uses the last `M+1` CLS tensors, normalizes adjacent
differences separately, applies four-head learned-query pooling, and projects
to 256 dimensions. The supplied attention uses `sqrt(embed_dim)` (default
`sqrt(768)`), not the usual per-head `sqrt(192)` divisor. This convention is
preserved; changing it would change the model. Using all 12 block differences
requires 13 states, including the appropriate pre-block state.

## Local and Frequency Branches

Sobel scores are computed on a weighted grayscale combination of `x_norm`,
not the separate unnormalized grayscale tensor. Each scale selects high and
low score windows independently under `no_grad`; the shared CNN remains
trainable. Effective `k = min(top_k, number_of_windows // 2)`. For 224-square
inputs, default scales and `k=4` give 16 patches. Requesting `k=8` gives 24,
not 32, because the 112-scale grid has only nine windows. Equal-score ties do
not guarantee disjoint high/low selections. Inputs must admit at least two
windows at each scale.

The frequency branch bilinearly resizes grayscale to 112 and 224, computes
centered `log(1 + abs(FFT))`, standardizes each spectrum over spatial bins,
encodes with the shared CNN, and averages the projected scale embeddings.
It does not compute a phase, DCT, or wavelet representation.

## Quality Statistics and Gate Gradients

The three raw descriptors are `log(1 + H0*W0)`,
`log(1 + variance(Laplacian(gray)))`, and the mean absolute FFT magnitude after
zeroing the DC coefficient. The last descriptor is an amplitude statistic,
not squared spectral energy; its mean includes the zeroed DC bin.

**Normalization requires verification before real training.** The source
contains fixed buffers `q_mean=[11.85, -3.40, 2.15]` and
`q_std=[0.95, 1.10, 0.65]`. There is no estimator or provenance for these moments
in the supplied code. In particular, a negative second mean cannot be the
empirical mean of the nonnegative implemented `log1p(variance)` descriptor.
The buffers are retained to avoid silently changing the supplied model.
Estimate consistent moments from source-training images only, record the
descriptor convention, and store the resulting buffers with the checkpoint
before training/evaluating a new model. Do not use target-query data for this.

With `detach_branch_state=True`, probabilities and entropies supplied to the
gate cannot backpropagate into branch logits through that state-input path.
The gate MLP itself is still trained through `z = sum(alpha_i*s_i) + bias`,
and each branch still receives a direct gradient from the weighted logit sum.
Disabling detach adds a second path via the dependence of `alpha` on logits.

## Training Objective

The objective is fused-logit BCE plus mean squared branch-probability
disagreement and a margin penalty on absolute cosine similarity of projected
features. Diversity averages the three unordered branch pairs. The loss's
projection layers are learned parameters; optimizing only `model.parameters()`
would leave those projections untrained. The loss contains no separate
per-branch supervised classification term.

## FSC and Metrics

The gradient fit optimizes CPU float32 `log_T` and `b` with full-batch Adam.
`exp(log_T)` is clamped to `[0.5, 8]` in the forward calculation. A clamp can
produce zero gradients outside its interval; this implementation does not
guarantee an optimum or provide a convergence monitor.

When both classes are present, the prototype uses the midpoint of class logit
means and their difference divided by four, clipped to the same interval.
FSC combines biases arithmetically and temperatures geometrically with
`w=K/(K+K0)`. The default inferred `K=N_support/2` equals samples per class only
for balanced support. Single-class support falls back to gradient fitting,
which is a computational fallback, not evidence of reliable calibration.
No class-prior adaptation is performed. Fit before prediction.

Positive-temperature FSC, temperature scaling, and temperature+bias preserve
logit order mathematically; finite-precision sigmoid/clipping can introduce
ties. The `PlattScaling` class is an unconstrained logistic fit without original
Platt target smoothing: its slope can be negative and reverse ordering.

ECE uses 15 equal-width bins of class-1 probability and compares mean
probability with mean binary label. This is ECE-binary, not top-label confidence
ECE. Brier and NLL are averaged over samples; probabilities are clipped to
`[1e-7, 1-1e-7]` before all three metrics. Smaller values are better.

## Plot and Test Provenance

`generate_figs.py` renders embedded summary arrays. It does not load prediction
files, estimate CIs, perform Holm correction, measure latency, or infer gate
weights. Statistical annotations must be checked against raw outputs before
publication. Two later layout-refinement blocks overwrite the initial versions
of the AUC/ECE and gate-weight plots, preserving the supplied script's final
outputs. Seven distinct filenames are produced, not all manuscript figures.

The unit tests and smoke script use synthetic tensors/logits. Passing them
establishes only the checked software behavior, not accuracy, generalization,
calibration superiority, baseline fairness, or agreement with manuscript tables.
