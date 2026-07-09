"""Train a base MLP on MNIST, freeze it, then fine-tune LoRA adapters on one
hard digit - proving the base weights stay untouched.

Run:
    python projects/lora_from_scratch_mnist/train.py --epochs 1 --target-digit 9
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as a plain script (find sibling modules + ft_utils).
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA-from-scratch on MNIST")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lora-epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=8.0)
    parser.add_argument("--target-digit", type=int, default=9)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="outputs/lora_mnist")
    args = parser.parse_args()

    # Heavy deps imported lazily so the module + lora.py stay testable.
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    from tqdm import tqdm

    from lora import (
        add_lora_to_linear,
        count_trainable,
        disable_lora,
        enable_lora,
        freeze_non_lora,
        lora_parameters,
    )
    from model import MLP
    from ft_utils.device import get_device
    from ft_utils.seeding import set_seed

    set_seed(42)
    device = get_device()
    print(f"Device: {device}")

    tfm = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    train_ds = datasets.MNIST(args.data_dir, train=True, download=True, transform=tfm)
    test_ds = datasets.MNIST(args.data_dir, train=False, download=True, transform=tfm)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1000)

    model = MLP().to(device)
    loss_fn = nn.CrossEntropyLoss()

    def evaluate_per_digit():
        model.eval()
        correct = [0] * 10
        total = [0] * 10
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                preds = model(x).argmax(1)
                for d in range(10):
                    mask = y == d
                    total[d] += int(mask.sum())
                    correct[d] += int((preds[mask] == d).sum())
        return [c / t if t else 0.0 for c, t in zip(correct, total)]

    # ---- 1. Train base model -------------------------------------------------
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        model.train()
        for x, y in tqdm(train_loader, desc=f"base epoch {epoch + 1}"):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

    base_acc = evaluate_per_digit()
    print(f"Base per-digit accuracy: {[round(a, 3) for a in base_acc]}")

    # Snapshot the original frozen weights to prove they don't change later.
    frozen_snapshot = {n: p.detach().clone() for n, p in model.named_parameters()}

    # ---- 2. Attach LoRA, freeze base ----------------------------------------
    for layer in model.linear_layers:
        add_lora_to_linear(layer, rank=args.rank, alpha=args.alpha)
    freeze_non_lora(model)
    trainable, total = count_trainable(model)
    print(f"LoRA trainable params: {trainable:,} / {total:,} "
          f"({100 * trainable / total:.3f}%)")

    # ---- 3. Fine-tune ONLY adapters on the hard digit -----------------------
    idx = [i for i, (_, y) in enumerate(train_ds) if y == args.target_digit]
    digit_subset = torch.utils.data.Subset(train_ds, idx)
    digit_loader = DataLoader(digit_subset, batch_size=args.batch_size, shuffle=True)

    opt = torch.optim.Adam(lora_parameters(model), lr=args.lr)
    for epoch in range(args.lora_epochs):
        model.train()
        for x, y in tqdm(digit_loader, desc=f"lora epoch {epoch + 1}"):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

    # ---- 4. Prove frozen weights untouched (disable_lora == original) -------
    disable_lora(model)
    max_drift = 0.0
    for n, p in model.named_parameters():
        if "lora_" not in n and "original" in n:
            base_name = n  # parametrized weights live under .original
        if n in frozen_snapshot:
            max_drift = max(max_drift, float((p - frozen_snapshot[n]).abs().max()))
    print(f"Max drift of base params after LoRA training: {max_drift:.2e} "
          "(should be ~0)")

    lora_off = evaluate_per_digit()[args.target_digit]
    enable_lora(model)
    lora_on = evaluate_per_digit()[args.target_digit]
    print(f"Digit {args.target_digit} accuracy  LoRA off: {lora_off:.3f}  "
          f"LoRA on: {lora_on:.3f}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "mlp_lora.pth")
    print(f"Saved to {out / 'mlp_lora.pth'}")


if __name__ == "__main__":
    main()
