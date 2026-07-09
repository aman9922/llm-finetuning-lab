"""Device auto-detection helpers."""
from __future__ import annotations


def get_device(prefer_mps: bool = True) -> str:
    """Return the best available torch device as a string.

    Order of preference: CUDA -> MPS (Apple Silicon, if ``prefer_mps``) -> CPU.
    torch is imported lazily so this module is importable without it (returns
    "cpu" in that case).
    """
    try:
        import torch
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    if prefer_mps and getattr(torch.backends, "mps", None) is not None:
        if torch.backends.mps.is_available():
            return "mps"
    return "cpu"


if __name__ == "__main__":
    print(f"Selected device: {get_device()}")
