# LLM Fine-Tuning Lab

[![CI](https://github.com/OWNER/llm-finetuning-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/llm-finetuning-lab/actions/workflows/ci.yml)

<!-- After pushing, replace OWNER with your GitHub username. -->

A hands-on lab of **five fine-tuning techniques across the modern LLM stack**,
each a clean, self-contained, runnable sub-project sharing a small utilities
package. Originally a pile of messy Kaggle notebooks, reorganized into a tidy,
documented monorepo.

It deliberately spans the full spectrum: **full-parameter** fine-tuning,
**parameter-efficient LoRA implemented from scratch**, **4-bit QLoRA** instruction
tuning of a 7B model, **encoder** classification, and **seq2seq** summarization -
i.e. decoder vs encoder vs encoder-decoder, and full FT vs LoRA vs QLoRA.

## The five techniques

| Project | Technique | What's trained | % of params trained | Hardware | Dataset | Use case |
|---|---|---|---|---|---|---|
| `gpt2_spam_classifier` | Full / partial fine-tune (decoder) | New 2-class head + last block + final LN | ~10-15% | CPU/GPU | UCI SMS Spam | Repurpose a pretrained decoder as a classifier |
| `lora_from_scratch_mnist` | LoRA (from scratch) | Low-rank adapters only | **< 1%** | CPU/GPU | MNIST | Cheap, swappable task adaptation |
| `qlora_finops_extractor` | 4-bit QLoRA (decoder) | LoRA adapters over a 4-bit frozen 7B | < 1% | **CUDA GPU only** | Synthetic FinOps emails | Tune a 7B model on one GPU for structured extraction |
| `distilbert_sentiment` | Full fine-tune (encoder) | All encoder weights + head | 100% | CPU/GPU | Financial-news sentiment | Text classification / understanding |
| `t5_summarization` | Full fine-tune (seq2seq) | All encoder-decoder weights | 100% | GPU recommended | billsum (CA) | Summarization / text-to-text |

## What this collection demonstrates
- **Architecture fluency:** decoder (GPT-2), encoder (DistilBERT), encoder-decoder (T5).
- **Tuning-method fluency:** full FT, partial freezing, LoRA (hand-rolled), QLoRA (4-bit).
- **Engineering depth:** a from-scratch LoRA `nn.Module` via `torch.nn.utils.parametrize`,
  a from-scratch GPT-2 with an OpenAI-checkpoint loader, a raw PyTorch training
  loop alongside the HF `Trainer`, and documented T4-GPU memory fixes for QLoRA.
- **Reproducible, testable code:** shared `ft_utils`, lazy heavy imports, and a
  CPU-only pytest suite.

## Repo layout
```
llm-finetuning-lab/
├── src/ft_utils/            # device, download (+ testable fallback), seeding, prompt_templates
├── projects/
│   ├── gpt2_spam_classifier/      # gpt2_model.py, load_weights.py, dataset.py, train.py, infer.py
│   ├── lora_from_scratch_mnist/   # lora.py, model.py, train.py
│   ├── qlora_finops_extractor/    # dataset.py (+JSON), train.py, infer.py
│   ├── distilbert_sentiment/      # train.py (Trainer), manual_loop.py
│   └── t5_summarization/          # train.py, infer.py
└── tests/                   # test_ft_utils, test_lora, test_finops_dataset (CPU, no network)
```

## Quickstart
```bash
python -m venv .venv && .venv\Scripts\activate    # Windows
pip install -r requirements.txt

# run the CPU test suite (no downloads, no GPU)
python -m pytest -q
```
Per-project quickstarts:
```bash
python projects/gpt2_spam_classifier/train.py --epochs 5
python projects/lora_from_scratch_mnist/train.py --epochs 1 --target-digit 9
python projects/qlora_finops_extractor/train.py --epochs 3        # CUDA GPU only
python projects/distilbert_sentiment/train.py --epochs 3 --csv data/financial_news.csv
python projects/distilbert_sentiment/manual_loop.py --epochs 3 --csv data/financial_news.csv
python projects/t5_summarization/train.py --epochs 3 --max-train 1000
```
Each `train.py` is `argparse`-driven (epochs, lr, batch size, output dir) and
guarded by `if __name__ == "__main__":`. See each project's `README.md` for goal,
approach, run command, and expected result.

## Hardware notes
- **QLoRA (`qlora_finops_extractor`) requires a CUDA GPU.** `bitsandbytes` 4-bit
  quantization does not run on CPU or Apple Silicon. A free Colab **T4** is enough;
  the code includes the standard T4 memory fixes (fp16 compute dtype, paged 8-bit
  optimizer, gradient checkpointing with `use_cache` toggling).
- The other four projects run on CPU (slowly) and on a single consumer GPU.
- Heavy dependencies (`transformers`, `peft`, `trl`, `bitsandbytes`, `torchvision`,
  `datasets`, `evaluate`) are **lazy-imported inside `main()`/train functions**, so
  `ft_utils`, the LoRA module, and the FinOps dataset are importable and testable
  without installing the full stack.

## Design conventions
- **src layout** with `pythonpath=["src"]` for tests (see `pyproject.toml`).
- Windows-friendly: `pathlib` / forward slashes throughout.
- Robust downloads with **primary + backup URLs**; the URL-fallback decision is a
  pure function (`ft_utils.download.select_urls`) so it is unit-tested without I/O.

## A note on the companion repo
`gpt2_spam_classifier` reuses a from-scratch GPT-2. A compact copy of the model
and the OpenAI weight loader is vendored here for self-containment; the full,
annotated build lives in the companion **`gpt2-from-scratch`** repo.
