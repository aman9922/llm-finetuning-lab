"""LoRA implemented from scratch as a torch parametrization.

The adapter is a low-rank update ``delta_W = scale * (B @ A)`` where
``A ~ N(0, 1)`` (shape rank x in_features), ``B = 0`` (shape out_features x rank)
and ``scale = alpha / rank``. Because B starts at zero, ``delta_W == 0`` at init,
so attaching the adapter does not change the network's outputs until training
begins - the classic LoRA initialization.

It is wired into an existing ``nn.Linear`` via
``torch.nn.utils.parametrize.register_parametrization`` so that ``layer.weight``
transparently becomes ``W + delta_W`` while the original ``W`` stays frozen.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LoRAParametrization(nn.Module):
    """Low-rank weight parametrization.

    The ``forward`` receives the original (frozen) weight matrix and returns the
    adapted weight ``W + scale * (B @ A)``.
    """

    def __init__(self, in_features: int, out_features: int, rank: int = 4,
                 alpha: float = 8.0, device=None):
        super().__init__()
        # A ~ N(0,1), B = 0  ->  B @ A = 0 at init.
        self.lora_A = nn.Parameter(torch.randn(rank, in_features, device=device))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank, device=device))
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.enabled = True

    def forward(self, original_weight: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return original_weight
        delta_w = self.scale * (self.lora_B @ self.lora_A)
        return original_weight + delta_w


def add_lora_to_linear(layer: nn.Linear, rank: int = 4, alpha: float = 8.0) -> None:
    """Register a LoRA parametrization on ``layer.weight`` in place."""
    from torch.nn.utils import parametrize

    device = layer.weight.device
    parametrize.register_parametrization(
        layer,
        "weight",
        LoRAParametrization(
            layer.in_features, layer.out_features, rank=rank, alpha=alpha, device=device
        ),
    )


def _iter_lora_modules(model: nn.Module):
    for module in model.modules():
        if isinstance(module, LoRAParametrization):
            yield module


def enable_lora(model: nn.Module, enabled: bool = True) -> None:
    """Toggle every LoRA adapter in ``model`` on/off (disable_lora == enable(False))."""
    for m in _iter_lora_modules(model):
        m.enabled = enabled


def disable_lora(model: nn.Module) -> None:
    enable_lora(model, False)


def lora_parameters(model: nn.Module):
    """Yield only the LoRA adapter parameters (for the optimizer)."""
    for name, param in model.named_parameters():
        if "lora_" in name:
            yield param


def freeze_non_lora(model: nn.Module) -> None:
    """Freeze every parameter that is not a LoRA adapter."""
    for name, param in model.named_parameters():
        param.requires_grad = "lora_" in name


def count_trainable(model: nn.Module) -> tuple[int, int]:
    """Return (trainable_params, total_params)."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
