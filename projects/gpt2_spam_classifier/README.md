# GPT-2 Spam Classifier (Full Fine-Tuning of a Decoder)

**Goal.** Repurpose pretrained GPT-2 (124M) as a binary SMS spam classifier by
swapping its language-model head for a 2-class linear head.

## Approach
- Load the official OpenAI GPT-2 weights into a from-scratch `GPTModel`
  (`gpt2_model.py` + `load_weights.py`). The full annotated build lives in the
  companion **`gpt2-from-scratch`** repo; a compact copy is vendored here so this
  project is self-contained.
- Replace `out_head` with `nn.Linear(emb_dim, 2)`.
- **Freeze everything except** the final transformer block, the final LayerNorm,
  and the new head - a cheap, effective partial fine-tune.
- Classification logits are taken from the **last token's** representation.
- Dataset: UCI **SMS Spam Collection** (downloaded + unzipped, with a Backblaze
  backup URL), class-balanced by downsampling ham, and wrapped in a `SpamDataset`
  that pads every example to a uniform max length.

## How to run
```bash
python projects/gpt2_spam_classifier/train.py --epochs 5
python projects/gpt2_spam_classifier/infer.py "WINNER!! Claim your free prize now"
```
First run downloads the GPT-2 checkpoint and the SMS corpus. The TF checkpoint
loader does a lazy `import tensorflow`.

## Expected result
~95%+ test accuracy after a few epochs. `classify_review(text, ...)` returns
`"spam"` / `"not spam"`.

## When to use full / partial fine-tuning
When you have enough labeled data and compute to update the model's own weights
(not just adapters), and want maximum task accuracy from a small base model.
