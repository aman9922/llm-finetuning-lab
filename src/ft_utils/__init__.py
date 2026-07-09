"""ft_utils: shared utilities for the llm-finetuning-lab sub-projects.

Heavy ML dependencies (torch, transformers, ...) are intentionally NOT imported
at package import time. Submodules that need torch import it lazily so that the
lightweight helpers (prompt_templates, seeding's pure-python parts) stay
importable in environments without the full ML stack.
"""

__all__ = ["device", "download", "seeding", "prompt_templates"]
__version__ = "0.1.0"
