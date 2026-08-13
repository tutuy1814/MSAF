#!/usr/bin/env bash
# Purpose: run the YAML-configured few-shot evaluation entry point.
# The wrapper enters the project root and calls eval.py in fewshot mode using
# the prototype-temperature calibration config. It is a compact command for
# checking that the FSC evaluation path works without typing the full CLI.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

python eval.py --config configs/calibration/fewshot_proto_temp.yaml --mode fewshot
