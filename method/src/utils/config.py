"""Configuration loading helpers for YAML-driven experiments.

All major experiments in the project are described by YAML files rather than
hard-coded Python arguments. This module loads those files into plain Python
dictionaries and provides small convenience helpers so train.py, eval.py, and
analysis scripts can share the same model, dataset, optimizer, and output
settings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out
