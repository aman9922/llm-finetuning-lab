"""Summarization inference: compare base t5-small vs the fine-tuned model."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

PREFIX = "summarize: "


def summarize(text: str, model_dir: str = "t5-small", max_new_tokens: int = 128) -> str:
    """Summarize ``text`` with the model at ``model_dir`` (a path or HF id)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
    model.eval()
    inputs = tokenizer(PREFIX + text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             num_beams=4, length_penalty=2.0)
    return tokenizer.decode(out[0], skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize text (base vs fine-tuned)")
    parser.add_argument("text", type=str)
    parser.add_argument("--finetuned-dir", type=str, default="outputs/t5_billsum")
    parser.add_argument("--base", type=str, default="t5-small")
    args = parser.parse_args()

    print("=== Base model ===")
    print(summarize(args.text, model_dir=args.base))
    print("\n=== Fine-tuned model ===")
    print(summarize(args.text, model_dir=args.finetuned_dir))


if __name__ == "__main__":
    main()
