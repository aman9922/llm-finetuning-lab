"""Inference for the QLoRA FinOps extractor: email text -> structured JSON."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))


def extract_json(
    email_text: str,
    adapter_dir: str = "outputs/qlora_finops",
    base_model: str = "HuggingFaceH4/zephyr-7b-beta",
    max_new_tokens: int = 128,
) -> dict:
    """Run the fine-tuned model on one email and return parsed JSON.

    GPU-only (loads the 4-bit base model). Lazy imports keep the module light.
    """
    import torch
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    from dataset import INSTRUCTION
    from ft_utils.prompt_templates import extract_response, format_prompt

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model, quantization_config=bnb_config, device_map="auto"
    )
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.config.use_cache = True  # re-enable KV cache for fast generation
    model.eval()

    prompt = format_prompt(INSTRUCTION, email_text)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             pad_token_id=tokenizer.pad_token_id)
    decoded = tokenizer.decode(out[0], skip_special_tokens=True)
    response = extract_response(decoded)
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        return {"_raw": response}


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract FinOps JSON from an email")
    parser.add_argument("email", type=str, help="email text")
    parser.add_argument("--adapter-dir", type=str, default="outputs/qlora_finops")
    args = parser.parse_args()
    print(json.dumps(extract_json(args.email, adapter_dir=args.adapter_dir), indent=2))


if __name__ == "__main__":
    main()
