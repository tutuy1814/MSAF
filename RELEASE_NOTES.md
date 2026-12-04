# Release Notes

## 2026-12-04: Revision Reference Supplement

- Added `revision/` alongside, not in place of, the original training code.
- Documented module inputs, the gate's gradient paths, loss projections, and
  the implemented calibration objective and support-size convention.
- Added a standalone dependency list and CPU-compatible unit/smoke tests.
- Replaced the supplement's machine-specific plotting destination with
  `--output-dir`; preserved its supplied numerical arrays.
- Clarified that synthetic checks and snapshot plots are not benchmark reruns.
- Recorded implementation limitations, including external MAE token extraction
  and the supplied quality-statistic normalization constants, in
  `revision/IMPLEMENTATION_NOTES.md`.

No datasets, checkpoints, private review correspondence, or manuscript files
are included. The original three source directories are unchanged.

## GitHub upload package

This package was prepared as a clean code release for manuscript review and
future GitHub upload.

Included directories:

- `method/`: core MSAF source code.
- `experiment_scripts/`: experiment execution, evaluation, calibration,
  robustness, significance, and result-summary scripts.
- `figure_scripts/`: manuscript architecture and result figure scripts.

Excluded materials:

- internal documentation and report drafts
- `archive`
- third-party baseline source trees
- datasets
- pretrained weights
- checkpoints
- large experiment outputs
- temporary logs and caches

Important notes before publishing:

- Check whether you want to add a formal open-source license.
- Replace server-specific absolute paths before claiming one-command
  reproducibility.
- Add download links or instructions for datasets and pretrained checkpoints.
- If AIDE or other third-party baselines are discussed, cite their official
  repositories and licenses rather than redistributing their full code without
  permission.
