"""Token estimates shared by ingestion (chunk budgets) and the classifiers (query cost)."""

import math


def estimate_tokens(text: str) -> int:
    """About four characters per token for English text; used for budgets and cost estimates."""
    return math.ceil(len(text) / 4)
