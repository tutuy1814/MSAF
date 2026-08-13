#!/usr/bin/env bash
# Purpose: launch the first-stage MSAF training configuration.
# This minimal wrapper resolves the project root, enters it, and runs train.py
# with the stage-1 GenImage configuration. It is useful for smoke-to-pilot
# training before the larger RINE or AIDE-scale experiments are executed.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

python train.py --config configs/fusion/msaf_stage1_genimage.yaml
