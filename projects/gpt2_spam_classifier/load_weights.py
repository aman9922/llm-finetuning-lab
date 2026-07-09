"""Load the official OpenAI GPT-2 (124M) TensorFlow checkpoint into our GPTModel.

TensorFlow is imported lazily (only needed to read the checkpoint). Weight files
are fetched with a primary OpenAI URL and a backup mirror.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

# Allow importing ft_utils when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

OPENAI_BASE = "https://openaipublic.blob.core.windows.net/gpt-2/models"
BACKUP_BASE = "https://f001.backblazeb2.com/file/LLMs-from-scratch/gpt2"

FILENAMES = [
    "checkpoint",
    "encoder.json",
    "hparams.json",
    "model.ckpt.data-00000-of-00001",
    "model.ckpt.index",
    "model.ckpt.meta",
    "vocab.bpe",
]


def download_gpt2(model_size: str = "124M", models_dir: str = "gpt2") -> Path:
    """Download all GPT-2 checkpoint files (primary + backup) and return the dir."""
    from ft_utils.download import download_file

    model_dir = Path(models_dir) / model_size
    model_dir.mkdir(parents=True, exist_ok=True)
    for fn in FILENAMES:
        primary = f"{OPENAI_BASE}/{model_size}/{fn}"
        backup = f"{BACKUP_BASE}/{model_size}/{fn}"
        download_file(primary, model_dir / fn, backup_url=backup)
    return model_dir


def load_gpt2_params(model_dir: str | Path):
    """Read the TF checkpoint into a nested dict of numpy arrays. Lazy TF import."""
    import tensorflow as tf  # heavy + optional

    model_dir = Path(model_dir)
    settings = json.loads((model_dir / "hparams.json").read_text())
    tf_ckpt_path = tf.train.latest_checkpoint(str(model_dir))

    params = {"blocks": [{} for _ in range(settings["n_layer"])]}
    for name, _ in tf.train.list_variables(tf_ckpt_path):
        arr = np.squeeze(tf.train.load_variable(tf_ckpt_path, name))
        parts = name.split("/")[1:]  # drop "model/"
        target = params
        if parts[0].startswith("h"):
            layer = int(parts[0][1:])
            target = params["blocks"][layer]
            parts = parts[1:]
        for key in parts[:-1]:
            target = target.setdefault(key, {})
        target[parts[-1]] = arr
    return settings, params


def _assign(left, right):
    import torch

    if left.shape != right.shape:
        raise ValueError(f"shape mismatch {left.shape} != {right.shape}")
    return torch.nn.Parameter(torch.tensor(right))


def load_weights_into_gpt(gpt, params) -> None:
    """Copy numpy ``params`` into a :class:`GPTModel` (in place)."""
    import torch  # noqa: F401

    gpt.pos_emb.weight = _assign(gpt.pos_emb.weight, params["wpe"])
    gpt.tok_emb.weight = _assign(gpt.tok_emb.weight, params["wte"])

    for b, block in enumerate(params["blocks"]):
        q_w, k_w, v_w = np.split(block["attn"]["c_attn"]["w"], 3, axis=-1)
        blk = gpt.trf_blocks[b]
        blk.att.W_query.weight = _assign(blk.att.W_query.weight, q_w.T)
        blk.att.W_key.weight = _assign(blk.att.W_key.weight, k_w.T)
        blk.att.W_value.weight = _assign(blk.att.W_value.weight, v_w.T)

        q_b, k_b, v_b = np.split(block["attn"]["c_attn"]["b"], 3, axis=-1)
        blk.att.W_query.bias = _assign(blk.att.W_query.bias, q_b)
        blk.att.W_key.bias = _assign(blk.att.W_key.bias, k_b)
        blk.att.W_value.bias = _assign(blk.att.W_value.bias, v_b)

        blk.att.out_proj.weight = _assign(blk.att.out_proj.weight,
                                          block["attn"]["c_proj"]["w"].T)
        blk.att.out_proj.bias = _assign(blk.att.out_proj.bias,
                                        block["attn"]["c_proj"]["b"])

        blk.ff.layers[0].weight = _assign(blk.ff.layers[0].weight,
                                          block["mlp"]["c_fc"]["w"].T)
        blk.ff.layers[0].bias = _assign(blk.ff.layers[0].bias,
                                        block["mlp"]["c_fc"]["b"])
        blk.ff.layers[2].weight = _assign(blk.ff.layers[2].weight,
                                          block["mlp"]["c_proj"]["w"].T)
        blk.ff.layers[2].bias = _assign(blk.ff.layers[2].bias,
                                        block["mlp"]["c_proj"]["b"])

        blk.norm1.scale = _assign(blk.norm1.scale, block["ln_1"]["g"])
        blk.norm1.shift = _assign(blk.norm1.shift, block["ln_1"]["b"])
        blk.norm2.scale = _assign(blk.norm2.scale, block["ln_2"]["g"])
        blk.norm2.shift = _assign(blk.norm2.shift, block["ln_2"]["b"])

    gpt.final_norm.scale = _assign(gpt.final_norm.scale, params["g"])
    gpt.final_norm.shift = _assign(gpt.final_norm.shift, params["b"])
    gpt.out_head.weight = _assign(gpt.out_head.weight, params["wte"])  # weight tying
