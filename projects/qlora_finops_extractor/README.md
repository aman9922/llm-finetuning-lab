# QLoRA FinOps JSON Extractor

**Goal.** Instruction-tune a 7B decoder LLM (Zephyr-7B-beta) with 4-bit QLoRA to
turn free-text FinOps emails into structured JSON:
`{issue_type, entity, amount_discrepancy, currency, department}`.

## Approach
- **4-bit base** via `BitsAndBytesConfig(load_in_4bit, nf4, double_quant,
  compute_dtype=float16)`, then `prepare_model_for_kbit_training`.
- **LoRA adapters** on attention projections: `LoraConfig(r=16, alpha=32,
  target_modules=["q_proj","v_proj"], dropout=0.05)`.
- **Training** with `trl`'s `SFTTrainer` + `SFTConfig`, Alpaca-style
  `### Instruction / ### Input / ### Response` prompts (`ft_utils.prompt_templates`).
- **Dataset** (`dataset.py` / `finops_dataset.json`): ~20 synthetic examples
  covering intercompany variance, accruals, budget overruns, duplicate payments,
  write-offs, FX variances, and tax discrepancies.

## T4-GPU memory fixes (documented in code)
- `bnb_4bit_compute_dtype=torch.float16` and `fp16=True`.
- `optim="paged_adamw_8bit"` (paged 8-bit optimizer) to survive OOM spikes.
- `gradient_checkpointing=True` with `use_cache=False` during training, then
  `use_cache=True` for fast inference generation.

## How to run
> Requires a CUDA GPU. `bitsandbytes` 4-bit will not run on CPU / Apple Silicon.
```bash
python projects/qlora_finops_extractor/train.py --epochs 3
python projects/qlora_finops_extractor/infer.py "Acme US and Acme UK show a 12,500 USD intercompany variance."
```
Regenerate the JSON dataset: `python projects/qlora_finops_extractor/dataset.py`.

## Expected result
After a few epochs the adapter reliably emits valid JSON with the five required
keys for held-out FinOps emails.

## When to use QLoRA
Fine-tune billion-parameter models on a single consumer / T4 GPU: the frozen base
is quantized to 4-bit (massive memory savings) while small LoRA adapters in
higher precision carry the learning.
