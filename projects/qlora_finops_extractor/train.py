"""4-bit QLoRA instruction tuning of Zephyr-7B-beta to extract structured JSON
from FinOps emails.

GPU-ONLY: bitsandbytes 4-bit quantization requires a CUDA device.

Run (on a CUDA GPU, e.g. a Colab T4):
    python projects/qlora_finops_extractor/train.py --epochs 3 --output-dir outputs/qlora_finops
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA FinOps JSON extractor")
    parser.add_argument("--model", type=str, default="HuggingFaceH4/zephyr-7b-beta")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--output-dir", type=str, default="outputs/qlora_finops")
    args = parser.parse_args()

    # Heavy / GPU-only imports kept lazy so dataset.py stays importable on CPU.
    import torch
    from datasets import Dataset
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from trl import SFTConfig, SFTTrainer

    from dataset import load_finops_dataset
    from ft_utils.prompt_templates import format_example
    from ft_utils.seeding import set_seed

    set_seed(42)

    if not torch.cuda.is_available():
        raise SystemExit(
            "QLoRA requires a CUDA GPU (bitsandbytes 4-bit). No CUDA device found."
        )

    # ---- T4 memory fix: nf4 + double quant + fp16 compute dtype --------------
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.config.use_cache = False  # required for gradient checkpointing in training
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    # ---- Build the SFT dataset ----------------------------------------------
    examples = load_finops_dataset()
    texts = [format_example(ex, include_response=True) + tokenizer.eos_token
             for ex in examples]
    ds = Dataset.from_dict({"text": texts})

    sft_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        fp16=True,                       # T4 memory fix
        optim="paged_adamw_8bit",        # paged/8-bit optimizer: T4 memory fix
        logging_steps=1,
        max_seq_length=args.max_seq_len,
        dataset_text_field="text",
        gradient_checkpointing=True,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=ds,
        peft_config=peft_config,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved QLoRA adapters to {args.output_dir}")


if __name__ == "__main__":
    main()
