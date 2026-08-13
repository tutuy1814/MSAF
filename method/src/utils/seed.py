"""Reproducibility utilities for experiments.

The functions in this file set Python, NumPy, and PyTorch random seeds and
optionally configure deterministic backend behavior. They are used by training,
evaluation, and few-shot sampling code so repeated runs with the same seed are
comparable in the paper's multi-seed and support-set protocols.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
