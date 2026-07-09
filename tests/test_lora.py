"""Tests for the from-scratch LoRA parametrization (skip if torch missing)."""
import sys
from pathlib import Path

import pytest

# Make the project module importable without installing it.
PROJ = Path(__file__).resolve().parents[1] / "projects" / "lora_from_scratch_mnist"
sys.path.insert(0, str(PROJ))


def test_lora_init_is_identity():
    torch = pytest.importorskip("torch")
    from lora import LoRAParametrization

    features_out, features_in = 8, 6
    base_weight = torch.randn(features_out, features_in)
    lora = LoRAParametrization(features_in, features_out, rank=4, alpha=8)

    # At init B == 0 so delta_W == 0 and forward must return base weight unchanged.
    out = lora(base_weight)
    assert torch.allclose(out, base_weight)


def test_lora_scale_is_alpha_over_rank():
    torch = pytest.importorskip("torch")
    from lora import LoRAParametrization

    lora = LoRAParametrization(6, 8, rank=4, alpha=8)
    assert lora.scale == pytest.approx(8 / 4)


def test_lora_output_shape_matches_base():
    torch = pytest.importorskip("torch")
    from lora import LoRAParametrization

    base_weight = torch.randn(8, 6)
    lora = LoRAParametrization(6, 8, rank=2, alpha=4)
    # Perturb B so delta_W != 0, output must still match base weight shape.
    with torch.no_grad():
        lora.lora_B.add_(0.5)
    out = lora(base_weight)
    assert out.shape == base_weight.shape
    assert not torch.allclose(out, base_weight)
