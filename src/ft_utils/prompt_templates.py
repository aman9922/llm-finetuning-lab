"""Instruction prompt formatting shared across instruction-tuning projects.

Uses the classic Alpaca-style ``### Instruction / ### Input / ### Response``
layout. Pure string manipulation - no heavy deps - so it is fully testable.
"""
from __future__ import annotations

from typing import Mapping, Optional

INSTRUCTION_TEMPLATE_WITH_INPUT = (
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n"
)

INSTRUCTION_TEMPLATE_NO_INPUT = (
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n"
)


def format_prompt(instruction: str, input_text: Optional[str] = None) -> str:
    """Render the prompt prefix (everything up to and including ``### Response:``).

    If ``input_text`` is empty/None the input section is omitted.
    """
    if input_text:
        return INSTRUCTION_TEMPLATE_WITH_INPUT.format(
            instruction=instruction.strip(), input=input_text.strip()
        )
    return INSTRUCTION_TEMPLATE_NO_INPUT.format(instruction=instruction.strip())


def format_example(example: Mapping[str, str], include_response: bool = True) -> str:
    """Format a full training example from a dict with instruction/input/output.

    When ``include_response`` is True the ``output`` is appended after the
    ``### Response:`` marker (training text). When False, returns just the prompt
    prefix (inference text).
    """
    prompt = format_prompt(example.get("instruction", ""), example.get("input", ""))
    if include_response:
        return prompt + str(example.get("output", "")).strip()
    return prompt


def extract_response(generated_text: str) -> str:
    """Pull the text after the final ``### Response:`` marker from a generation."""
    marker = "### Response:"
    if marker in generated_text:
        return generated_text.rsplit(marker, 1)[-1].strip()
    return generated_text.strip()
