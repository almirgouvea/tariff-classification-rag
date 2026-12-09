"""What an LLM call costs, from the token counts the provider reports.

The cost is computed here, not taken from a tracing service, so every answer carries its
cost even when tracing is off. Anthropic bills thinking as output and includes it in the
output token count.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input_per_mtok: float
    output_per_mtok: float


PRICES_CHECKED_ON = "2026-12-08"
PRICES: dict[str, Price] = {
    # Prompts up to 100K tokens; this project's prompts are about a thousand.
    "claude-haiku-5-5": Price(input_per_mtok=0.10, output_per_mtok=0.50),
}


def cost_usd(price: Price, input_tokens: int | None, output_tokens: int | None) -> float | None:
    """The cost of one call, or None when the provider did not report its usage."""
    if input_tokens is None or output_tokens is None:
        return None
    return (input_tokens * price.input_per_mtok + output_tokens * price.output_per_mtok) / 1_000_000
