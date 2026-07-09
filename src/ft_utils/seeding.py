"""Reproducibility helpers."""
from __future__ import annotations

import os
import random


def set_seed(seed: int = 42, deterministic_torch: bool = True) -> int:
    """Seed Python, NumPy and torch RNGs (when available).

    Always seeds the stdlib ``random`` and ``PYTHONHASHSEED``. NumPy and torch
    are seeded only if importable, so this is safe to call in lightweight
    environments. Returns the seed for convenience.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    return seed
