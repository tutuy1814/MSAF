# Release Notes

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
