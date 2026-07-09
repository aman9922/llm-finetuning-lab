"""The same DistilBERT sentiment fine-tune, but with a raw PyTorch training loop
instead of the Trainer - to demonstrate what the abstraction hides.

Shows: DataLoader + DataCollatorWithPadding (dynamic padding), AdamW,
get_scheduler linear warmup, and a tqdm progress loop.

Run:
    python projects/distilbert_sentiment/manual_loop.py --epochs 3 --csv data/financial_news.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

LABEL2ID = {"neutral": 0, "positive": 1, "negative": 2}


def main() -> None:
    parser = argparse.ArgumentParser(description="DistilBERT sentiment (manual loop)")
    parser.add_argument("--csv", type=str, default="data/financial_news.csv")
    parser.add_argument("--model", type=str, default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--output-dir", type=str, default="outputs/distilbert_manual")
    args = parser.parse_args()

    import pandas as pd
    import torch
    from datasets import Dataset
    from sklearn.metrics import accuracy_score, f1_score
    from torch.optim import AdamW
    from torch.utils.data import DataLoader
    from tqdm import tqdm
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        get_scheduler,
    )

    from ft_utils.device import get_device
    from ft_utils.seeding import set_seed

    set_seed(42)
    device = get_device()
    print(f"Device: {device}")

    df = pd.read_csv(args.csv, encoding="latin-1", header=None, names=["label", "text"])
    df = df[df["label"].isin(LABEL2ID)]
    df["labels"] = df["label"].map(LABEL2ID)

    ds = Dataset.from_pandas(df[["text", "labels"]], preserve_index=False)
    ds = ds.train_test_split(test_size=0.2, seed=42)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def tok(batch):
        return tokenizer(batch["text"], truncation=True)

    ds = ds.map(tok, batched=True, remove_columns=["text"])
    ds.set_format("torch")
    collator = DataCollatorWithPadding(tokenizer=tokenizer)  # dynamic padding per batch

    train_loader = DataLoader(ds["train"], batch_size=args.batch_size, shuffle=True,
                              collate_fn=collator)
    eval_loader = DataLoader(ds["test"], batch_size=args.batch_size, collate_fn=collator)

    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=3)
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr)
    num_steps = args.epochs * len(train_loader)
    scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=int(args.warmup_ratio * num_steps),
        num_training_steps=num_steps,
    )

    for epoch in range(args.epochs):
        model.train()
        for batch in tqdm(train_loader, desc=f"epoch {epoch + 1}"):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            outputs.loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        # ---- eval ----
        model.eval()
        preds, refs = [], []
        with torch.no_grad():
            for batch in eval_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                logits = model(**batch).logits
                preds.extend(logits.argmax(-1).cpu().tolist())
                refs.extend(batch["labels"].cpu().tolist())
        acc = accuracy_score(refs, preds)
        f1 = f1_score(refs, preds, average="weighted", zero_division=0)
        print(f"  epoch {epoch + 1}: acc={acc:.3f} f1={f1:.3f}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
