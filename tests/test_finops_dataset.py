"""Tests for the synthetic FinOps QLoRA dataset (no heavy deps)."""
import json
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1] / "projects" / "qlora_finops_extractor"
sys.path.insert(0, str(PROJ))

from dataset import REQUIRED_OUTPUT_KEYS, load_finops_dataset  # noqa: E402


def test_dataset_loads_min_examples():
    data = load_finops_dataset()
    assert len(data) >= 18


def test_every_example_has_required_keys():
    data = load_finops_dataset()
    for ex in data:
        assert set(("instruction", "input", "output")).issubset(ex.keys())
        assert ex["instruction"].strip()
        assert ex["input"].strip()
        assert ex["output"].strip()


def test_every_output_is_valid_json_with_required_keys():
    data = load_finops_dataset()
    for ex in data:
        parsed = json.loads(ex["output"])
        for key in REQUIRED_OUTPUT_KEYS:
            assert key in parsed, f"missing {key} in {parsed}"
