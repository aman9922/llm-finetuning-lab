"""Inference for the GPT-2 spam classifier."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))


def classify_review(
    text: str,
    model,
    tokenizer,
    device: str = "cpu",
    max_length: int = 120,
    pad_token_id: int = 50256,
) -> str:
    """Classify a single SMS as 'spam' or 'not spam' using the last-token logits."""
    import torch

    model.eval()
    ids = tokenizer.encode(text)[:max_length]
    ids += [pad_token_id] * (max_length - len(ids))
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)[:, -1, :]
    return "spam" if int(logits.argmax(-1)) == 1 else "not spam"


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify an SMS as spam")
    parser.add_argument("text", type=str)
    parser.add_argument("--checkpoint", type=str, default="outputs/gpt2_spam/gpt2_spam.pth")
    args = parser.parse_args()

    import tiktoken
    import torch

    from gpt2_model import GPT2_CONFIG_124M, GPTModel
    from ft_utils.device import get_device

    device = get_device()
    ckpt = torch.load(args.checkpoint, map_location=device)
    model = GPTModel(GPT2_CONFIG_124M)
    model.out_head = torch.nn.Linear(GPT2_CONFIG_124M["emb_dim"], 2)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    tokenizer = tiktoken.get_encoding("gpt2")
    label = classify_review(args.text, model, tokenizer, device=device,
                            max_length=ckpt.get("max_length", 120))
    print(f"{label}: {args.text}")


if __name__ == "__main__":
    main()
