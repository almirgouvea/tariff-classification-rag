"""Turn a split ruling into chunks, each starting with a line that says where it came from.

A chunk of analysis on its own ("the essential character is imparted by the magnet") does
not say which product it is about; the context header (ruling, date, subject, section) does,
and it is embedded together with the body. Sections are cut into groups of whole paragraphs
under a token budget; a paragraph longer than the budget is cut at sentence boundaries.
"""

import math
from datetime import date
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

from tariff_classifier.ingestion.rulings import RulingSections, split_sentences

Section = Literal["description", "analysis", "holding", "hts_line", "window"]
Chunking = Literal["sections", "windows"]

MAX_CHUNK_TOKENS: Final = 1500
CHANGED_CODE_NOTE: Final = " Note: code no longer in the current HTS."
_JOIN = "\n\n"


class ChunkDraft(BaseModel):
    model_config = ConfigDict(frozen=True)

    section: Section
    position: int
    text: str
    tokens: int


def estimate_tokens(text: str) -> int:
    """About four characters per token for English text; used for budgets and cost estimates."""
    return math.ceil(len(text) / 4)


def _header(number: str, ruling_date: date, subject: str, section: Section, note: str) -> str:
    return (
        f"Ruling {number} ({ruling_date:%Y-%m-%d}). Subject: {subject}. Section: {section}.{note}"
    )


def _pieces(units: tuple[str, ...], budget: int) -> list[str]:
    """Units that fit the budget as they are; longer ones cut into groups of sentences."""
    pieces: list[str] = []
    for unit in units:
        if estimate_tokens(unit) <= budget:
            pieces.append(unit)
            continue
        current = ""
        for sentence in split_sentences(unit):
            candidate = f"{current} {sentence}".strip()
            if current and estimate_tokens(candidate) > budget:
                pieces.append(current)
                current = sentence
            else:
                current = candidate
        if current:
            pieces.append(current)
    return pieces


def _groups(header: str, units: tuple[str, ...], max_tokens: int) -> list[str]:
    budget = max_tokens - estimate_tokens(header + _JOIN)
    texts: list[str] = []
    body = ""
    for piece in _pieces(units, budget):
        candidate = f"{body}{_JOIN}{piece}" if body else piece
        if body and estimate_tokens(header + _JOIN + candidate) > max_tokens:
            texts.append(header + _JOIN + body)
            body = piece
        else:
            body = candidate
    if body:
        texts.append(header + _JOIN + body)
    return texts


def ruling_chunks(
    number: str,
    ruling_date: date,
    sections: RulingSections,
    *,
    codes_current: bool,
    max_tokens: int = MAX_CHUNK_TOKENS,
) -> list[ChunkDraft]:
    note = "" if codes_current else CHANGED_CODE_NOTE
    chunks: list[ChunkDraft] = []
    parts: tuple[tuple[Section, tuple[str, ...]], ...] = (
        ("description", sections.description),
        ("analysis", sections.analysis),
        ("holding", sections.holding),
    )
    for section, units in parts:
        header = _header(number, ruling_date, sections.subject, section, note)
        for text in _groups(header, units, max_tokens):
            chunks.append(
                ChunkDraft(
                    section=section,
                    position=len(chunks),
                    text=text,
                    tokens=estimate_tokens(text),
                )
            )
    return chunks
