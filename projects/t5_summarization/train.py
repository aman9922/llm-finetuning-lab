"""Fine-tune t5-small on billsum (California legislation) for summarization.

Run:
    python projects/t5_summarization/train.py --epochs 3 --output-dir outputs/t5_billsum
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

PREFIX = "summarize: "


def main() -> None:
    parser = argparse.ArgumentParser(description="t5-small billsum summarization")
    parser.add_argument("--model", type=str, default="t5-small")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-input", type=int, default=512)
    parser.add_argument("--max-target", type=int, default=128)
    parser.add_argument("--max-train", type=int, default=0,
                        help="cap training examples (0 = all)")
    parser.add_argument("--output-dir", type=str, default="outputs/t5_billsum")
    args = parser.parse_args()

    import evaluate
    import nltk
    import numpy as np
    from datasets import load_dataset
    from transformers import (
        AutoModelForSeq2SeqLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainer,
        Seq2SeqTrainingArguments,
    )

    from ft_utils.seeding import set_seed

    set_seed(42)
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

    dataset = load_dataset("billsum", split="ca_test")  # California subset
    dataset = dataset.train_test_split(test_size=0.2, seed=42)
    if args.max_train:
        dataset["train"] = dataset["train"].select(
            range(min(args.max_train, len(dataset["train"])))
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def preprocess(batch):
        inputs = [PREFIX + t for t in batch["text"]]
        model_inputs = tokenizer(inputs, max_length=args.max_input, truncation=True)
        labels = tokenizer(text_target=batch["summary"],
                           max_length=args.max_target, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = dataset.map(preprocess, batched=True,
                            remove_columns=dataset["train"].column_names)

    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    rouge = evaluate.load("rouge")

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        # ROUGE expects newline-separated sentences.
        decoded_preds = ["\n".join(nltk.sent_tokenize(p.strip())) for p in decoded_preds]
        decoded_labels = ["\n".join(nltk.sent_tokenize(l.strip())) for l in decoded_labels]
        result = rouge.compute(predictions=decoded_preds, references=decoded_labels,
                               use_stemmer=True)
        return {k: round(v * 100, 4) for k, v in result.items()}

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        predict_with_generate=True,
        fp16=True,
        logging_steps=20,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    print(trainer.evaluate())
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
