"""Fine-tune GPT-2 (124M) for SMS spam classification.

Strategy: load pretrained GPT-2 weights, replace the LM head with a 2-class
linear head, freeze everything except the final transformer block + final
LayerNorm + the new head. Classification logits are read from the LAST token.

Run:
    python projects/gpt2_spam_classifier/train.py --epochs 5 --output-dir outputs/gpt2_spam
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description="GPT-2 spam classifier fine-tuning")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--model-dir", type=str, default="gpt2")
    parser.add_argument("--output-dir", type=str, default="outputs/gpt2_spam")
    args = parser.parse_args()

    import tiktoken
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    from dataset import (
        download_and_extract,
        load_balanced_dataframe,
        make_spam_dataset,
        split_dataframe,
    )
    from gpt2_model import GPT2_CONFIG_124M, GPTModel
    from load_weights import download_gpt2, load_gpt2_params, load_weights_into_gpt
    from ft_utils.device import get_device
    from ft_utils.seeding import set_seed

    set_seed(42)
    device = get_device()
    print(f"Device: {device}")

    # ---- Data ---------------------------------------------------------------
    tsv = download_and_extract(args.data_dir)
    df = load_balanced_dataframe(tsv)
    train_df, val_df, test_df = split_dataframe(df)
    tokenizer = tiktoken.get_encoding("gpt2")

    train_ds = make_spam_dataset(train_df, tokenizer)
    max_len = train_ds.max_length
    val_ds = make_spam_dataset(val_df, tokenizer, max_length=max_len)
    test_ds = make_spam_dataset(test_df, tokenizer, max_length=max_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    # ---- Model: pretrained GPT-2 + 2-class head -----------------------------
    model = GPTModel(GPT2_CONFIG_124M)
    model_dir = download_gpt2("124M", args.model_dir)
    _, params = load_gpt2_params(model_dir)
    load_weights_into_gpt(model, params)

    for p in model.parameters():
        p.requires_grad = False
    model.out_head = torch.nn.Linear(GPT2_CONFIG_124M["emb_dim"], 2)
    for p in model.trf_blocks[-1].parameters():
        p.requires_grad = True
    for p in model.final_norm.parameters():
        p.requires_grad = True
    for p in model.out_head.parameters():
        p.requires_grad = True
    model.to(device)

    def accuracy(loader):
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)[:, -1, :]  # last-token logits
                correct += int((logits.argmax(-1) == y).sum())
                total += y.numel()
        return correct / total if total else 0.0

    loss_fn = torch.nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=0.1
    )

    for epoch in range(args.epochs):
        model.train()
        for x, y in tqdm(train_loader, desc=f"epoch {epoch + 1}"):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)[:, -1, :]
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
        print(f"  epoch {epoch + 1}: val acc = {accuracy(val_loader):.3f}")

    print(f"Test accuracy: {accuracy(test_loader):.3f}")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "max_length": max_len},
               out / "gpt2_spam.pth")
    print(f"Saved to {out / 'gpt2_spam.pth'}")


if __name__ == "__main__":
    main()
