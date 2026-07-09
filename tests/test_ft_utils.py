"""Tests for the shared ft_utils package (CPU, no network)."""
import importlib

import pytest

from ft_utils import prompt_templates, seeding
from ft_utils.download import select_urls


# --------------------------------------------------------------------------- #
# download URL-selection / fallback logic (no network)
# --------------------------------------------------------------------------- #
def test_select_urls_primary_only():
    assert select_urls("http://a") == ["http://a"]


def test_select_urls_with_distinct_backup():
    assert select_urls("http://a", "http://b") == ["http://a", "http://b"]


def test_select_urls_dedupes_identical_backup():
    assert select_urls("http://a", "http://a") == ["http://a"]


def test_select_urls_ignores_empty_backup():
    assert select_urls("http://a", "") == ["http://a"]
    assert select_urls("http://a", None) == ["http://a"]


# --------------------------------------------------------------------------- #
# prompt templates (pure string logic)
# --------------------------------------------------------------------------- #
def test_format_prompt_with_input():
    p = prompt_templates.format_prompt("Do X", "context")
    assert "### Instruction:" in p
    assert "### Input:" in p
    assert p.rstrip().endswith("### Response:")


def test_format_prompt_without_input_omits_section():
    p = prompt_templates.format_prompt("Do X")
    assert "### Input:" not in p
    assert "### Response:" in p


def test_format_example_includes_response():
    ex = {"instruction": "Do X", "input": "ctx", "output": "result"}
    text = prompt_templates.format_example(ex, include_response=True)
    assert text.rstrip().endswith("result")


def test_extract_response_roundtrip():
    ex = {"instruction": "Do X", "input": "ctx", "output": "the-answer"}
    full = prompt_templates.format_example(ex, include_response=True)
    assert prompt_templates.extract_response(full) == "the-answer"


# --------------------------------------------------------------------------- #
# seeding determinism (skip if torch missing)
# --------------------------------------------------------------------------- #
def test_set_seed_returns_seed():
    assert seeding.set_seed(123) == 123


def test_set_seed_torch_deterministic():
    torch = pytest.importorskip("torch")
    seeding.set_seed(7)
    a = torch.rand(5)
    seeding.set_seed(7)
    b = torch.rand(5)
    assert torch.equal(a, b)
