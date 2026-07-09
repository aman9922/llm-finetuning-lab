# T5 Summarization (Seq2Seq Fine-Tuning)

**Goal.** Fine-tune `t5-small` to summarize California legislation from the
**billsum** dataset.

## Approach
- T5 is text-to-text: inputs are prefixed with `"summarize: "`.
- Tokenize with `text_target` for the labels; batch with
  `DataCollatorForSeq2Seq` (pads inputs and labels, handles `-100`).
- Train with `Seq2SeqTrainer` + `Seq2SeqTrainingArguments`
  (`predict_with_generate=True`, `fp16=True`).
- Evaluate with **ROUGE** (`evaluate` + `nltk` sentence tokenization).

## How to run
```bash
python projects/t5_summarization/train.py --epochs 3 --max-train 1000
python projects/t5_summarization/infer.py "The people of the State of California do enact as follows: ..."
```
`infer.py` prints the **base** vs **fine-tuned** summary side by side so the lift
is visible. First run downloads billsum via `datasets`.

## Expected result
Higher ROUGE-1/2/L for the fine-tuned model vs base t5-small, and noticeably more
on-topic, legislation-style summaries.

## When to use seq2seq (encoder-decoder)
Tasks that transform one sequence into another - summarization, translation,
rewriting - where you need a separate encoder to read and a decoder to generate.
