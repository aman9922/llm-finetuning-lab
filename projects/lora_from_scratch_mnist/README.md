# LoRA From Scratch (MNIST)

**Goal.** Implement Low-Rank Adaptation (LoRA) from first principles - no `peft` -
and use it to specialize a frozen MLP on a single hard digit.

## Approach
- `lora.py` defines `LoRAParametrization`, an `nn.Module` that returns
  `W + (alpha/rank) * (B @ A)`. With `A ~ N(0, 1)` and `B = 0`, the update is
  exactly zero at initialization, so attaching adapters is a no-op until trained.
- It is wired in via `torch.nn.utils.parametrize.register_parametrization`, so
  `layer.weight` transparently becomes the adapted weight while the original
  weight stays frozen under `layer.parametrizations.weight.original`.
- Train the base `MLP` (`model.py`) on full MNIST, freeze it, attach adapters,
  then train **only** the adapters on one target digit (default `9`).
- `enable_lora` / `disable_lora` toggle the adapters to prove the base weights
  are untouched (max drift ~0).

## How to run
```bash
python projects/lora_from_scratch_mnist/train.py --epochs 1 --lora-epochs 1 --target-digit 9
```
Downloads MNIST via `torchvision` on first run.

## Expected result
- Adapters add **< 1%** of total parameters.
- Base weights show ~0 drift after adapter training (printed).
- Target-digit accuracy improves with `LoRA on` vs `LoRA off`.

## When to use LoRA
Adapt a large frozen model to a new task/domain with a tiny number of trainable
parameters and swappable adapters - far cheaper than full fine-tuning, with no
inference-time cost once merged.
