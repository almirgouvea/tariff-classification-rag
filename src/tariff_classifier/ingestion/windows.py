"""Cut a split ruling into fixed-size windows of sentences that overlap.

The second chunking strategy, compared with `sections` in stage 6. It reads the same cleaned
and redacted text, description then analysis then holding, as one run of sentences, and cuts
it into windows of about WINDOW_TOKENS, always at sentence boundaries. Each window starts
with the last sentences of the previous one, up to OVERLAP_TOKENS, so a point made across a
cut is whole in at least one window. A sentence longer than a window is a window of its own.
Each window starts with a context header (ruling, date, subject), like the section chunks.
"""

from datetime import date
from typing import Final

from tariff_classifier.ingestion.chunking import CHANGED_CODE_NOTE, ChunkDraft, estimate_tokens
from tariff_classifier.ingestion.rulings import RulingSections, split_sentences

WINDOW_TOKENS: Final = 400
OVERLAP_TOKENS: Final = 80
_JOIN = "\n\n"


def _header(number: str, ruling_date: date, subject: str, note: str) -> str:
    return f"Ruling {number} ({ruling_date:%Y-%m-%d}). Subject: {subject}.{note}"


def _size(sentences: list[str]) -> int:
    return estimate_tokens(" ".join(sentences))


def _tail(sentences: list[str], budget: int) -> list[str]:
    """The last sentences whose total stays within `budget` (possibly none)."""
    tail: list[str] = []
    for sentence in reversed(sentences):
        if _size([sentence, *tail]) > budget:
            break
        tail.insert(0, sentence)
    return tail if len(tail) < len(sentences) else tail[1:]


def _windows(sentences: list[str], budget: int, overlap_tokens: int) -> list[list[str]]:
    windows: list[list[str]] = []
    current: list[str] = []
    fresh = 0  # sentences in `current` that no earlier window holds
    for sentence in sentences:
        if fresh and _size([*current, sentence]) > budget:
            windows.append(current)
            current = _tail(current, overlap_tokens)
            fresh = 0
            if current and _size([*current, sentence]) > budget:
                current = []
        current.append(sentence)
        fresh += 1
    if fresh:
        windows.append(current)
    return windows


def window_chunks(
    number: str,
    ruling_date: date,
    sections: RulingSections,
    *,
    codes_current: bool,
    window_tokens: int = WINDOW_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[ChunkDraft]:
    note = "" if codes_current else CHANGED_CODE_NOTE
    header = _header(number, ruling_date, sections.subject, note)
    budget = window_tokens - estimate_tokens(header + _JOIN)
    units = (*sections.description, *sections.analysis, *sections.holding)
    sentences = [s for unit in units for s in split_sentences(unit) if s.strip()]
    chunks: list[ChunkDraft] = []
    for window in _windows(sentences, budget, overlap_tokens):
        text = header + _JOIN + " ".join(window)
        chunks.append(
            ChunkDraft(
                section="window",
                position=len(chunks),
                text=text,
                tokens=estimate_tokens(text),
            )
        )
    return chunks
