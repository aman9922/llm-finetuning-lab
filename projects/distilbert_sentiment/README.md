# DistilBERT Financial-News Sentiment (Encoder Fine-Tuning)

**Goal.** Fine-tune `distilbert-base-uncased` for 3-class sentiment
(neutral / positive / negative) on financial-news headlines.

## Approach
Two equivalent training scripts, on purpose:
- **`train.py`** - the high-level Hugging Face `Trainer` with `TrainingArguments`,
  `DataCollatorWithPadding`, and a `compute_metrics` returning accuracy plus
  weighted f1/precision/recall (sklearn).
- **`manual_loop.py`** - the *same* fine-tune written as a raw PyTorch loop:
  `DataLoader` + `DataCollatorWithPadding` (dynamic per-batch padding), `AdamW`,
  `get_scheduler` linear warmup, and a `tqdm` loop. This shows what `Trainer`
  abstracts away.

## Data
Kaggle **"Sentiment Analysis for Financial News"** (the all-data CSV: column 0 =
label, column 1 = headline, latin-1 encoded). Download it from Kaggle and save as
`data/financial_news.csv` (or pass `--csv`).

## How to run
```bash
python projects/distilbert_sentiment/train.py       --epochs 3 --csv data/financial_news.csv
python projects/distilbert_sentiment/manual_loop.py --epochs 3 --csv data/financial_news.csv
```

## Expected result
~80-85% accuracy / weighted-F1 on the held-out split after 3 epochs.

## When to use an encoder (BERT-family)
Best for *understanding* tasks - classification, NER, retrieval - where you map
text to a label, not generate text. Bidirectional attention beats decoders here.
