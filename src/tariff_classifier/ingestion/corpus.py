"""Choose what enters the index, and prepare it: rulings without personal data, HTS lines.

Rulings come from the manifest (`kept` rows), never from listing the raw folder, and none
in `evals/index_exclusions.csv` gets in, nor one that revokes or modifies such a ruling
(rule 5). Revoked rulings are no precedent and stay out. The requester's names are replaced
by "[requester]"; a ruling with any chunk the personal-data detectors still flag is refused
whole, and the refusal is recorded for the author's review.
"""

import csv
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from tariff_classifier.domain.models import HTSCode
from tariff_classifier.evalset.redact import common_words, redact, requester_terms
from tariff_classifier.ingestion.chunking import (
    ChunkDraft,
    Chunking,
    estimate_tokens,
    ruling_chunks,
)
from tariff_classifier.ingestion.hts_lines import HtsLine
from tariff_classifier.ingestion.personal import personal_data_hits
from tariff_classifier.ingestion.rulings import RulingSections, split_ruling
from tariff_classifier.ingestion.windows import window_chunks

RULING_URL = "https://rulings.cbp.gov/ruling/{number}"
_CHAPTER = "85"

COUNT_KEYS = (
    "manifest_rows",
    "kept",
    "excluded",
    "revokes_or_modifies_excluded",
    "revoked",
    "missing_text",
    "refused_personal_data",
    "unrecognized",
    "rulings_indexed",
    "codes_not_current",
    "chunks_description",
    "chunks_analysis",
    "chunks_holding",
    "chunks_window",
    "hts_lines",
)


class DocumentDraft(BaseModel):
    model_config = ConfigDict(frozen=True)

    source: Literal["ruling", "hts"]
    ref: str
    ruling_date: date | None
    codes: tuple[str, ...]
    codes_current: bool
    title: str
    url: str | None
    chunks: tuple[ChunkDraft, ...]


class Refusal(BaseModel):
    model_config = ConfigDict(frozen=True)

    number: str
    kind: str
    snippet: str


class Corpus(BaseModel):
    model_config = ConfigDict(frozen=True)

    documents: tuple[DocumentDraft, ...]
    refused: tuple[Refusal, ...]
    counts: dict[str, int]


def read_exclusions(path: Path) -> frozenset[str]:
    """Ruling numbers the index must never contain. FileNotFoundError if the file is missing."""
    with path.open(encoding="utf-8", newline="") as handle:
        return frozenset(row["ruling_number"] for row in csv.DictReader(handle))


def _numbers(field: str) -> set[str]:
    return {part.strip() for part in field.split(";") if part.strip()}


def _codes(row: Mapping[str, str]) -> tuple[str, ...]:
    return tuple(
        str(HTSCode.parse(code))
        for code in sorted(_numbers(row.get("tariffs", "")))
        if code.replace(".", "").startswith(_CHAPTER)
    )


def _left_out(row: Mapping[str, str], excluded: frozenset[str]) -> str | None:
    """Why a kept manifest row stays out of the index (a count key), or None if it goes in."""
    if row["ruling_number"] in excluded:
        return "excluded"
    if (_numbers(row.get("revokes", "")) | _numbers(row.get("modifies", ""))) & excluded:
        return "revokes_or_modifies_excluded"
    if row.get("revoked_by", "").strip() or row.get("operationally_revoked") == "true":
        return "revoked"
    return None


def index_candidates(rows: Sequence[Mapping[str, str]], excluded: frozenset[str]) -> list[str]:
    """The rulings the index would hold if every text were on disk, in manifest order."""
    return [
        row["ruling_number"]
        for row in rows
        if row.get("kept") == "true" and _left_out(row, excluded) is None
    ]


def _select(
    rows: Sequence[Mapping[str, str]],
    excluded: frozenset[str],
    texts: Mapping[str, str],
    counts: Counter[str],
) -> list[Mapping[str, str]]:
    selected = []
    for row in rows:
        number = row["ruling_number"]
        if row.get("kept") != "true":
            continue
        counts["kept"] += 1
        reason = _left_out(row, excluded)
        if reason is not None:
            counts[reason] += 1
        elif number not in texts:
            counts["missing_text"] += 1
        else:
            selected.append(row)
    return selected


def _redacted(sections: RulingSections, terms: frozenset[str]) -> RulingSections:
    def clean(units: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(redact(unit, terms) for unit in units)

    return sections.model_copy(
        update={
            "subject": redact(sections.subject, terms),
            "description": clean(sections.description),
            "analysis": clean(sections.analysis),
            "holding": clean(sections.holding),
        }
    )


def _hts_document(line: HtsLine) -> DocumentDraft:
    chunk = ChunkDraft(
        section="hts_line", position=0, text=line.text, tokens=estimate_tokens(line.text)
    )
    return DocumentDraft(
        source="hts",
        ref=str(line.code),
        ruling_date=None,
        codes=(str(line.code),),
        codes_current=True,
        title=line.text,
        url=None,
        chunks=(chunk,),
    )


def build_corpus(
    rows: Sequence[Mapping[str, str]],
    excluded: frozenset[str],
    texts: Mapping[str, str],
    hts: Sequence[HtsLine],
    *,
    chunking: Chunking = "sections",
) -> Corpus:
    counts: Counter[str] = Counter({key: 0 for key in COUNT_KEYS})
    counts["manifest_rows"] = len(rows)
    selected = sorted(_select(rows, excluded, texts, counts), key=lambda r: r["ruling_number"])

    split = {row["ruling_number"]: split_ruling(texts[row["ruling_number"]]) for row in selected}
    common = common_words(
        (
            " ".join(s.description + s.analysis + s.holding),
            requester_terms(texts[number]),
        )
        for number, s in split.items()
    )

    documents: list[DocumentDraft] = []
    refused: list[Refusal] = []
    for row in selected:
        number = row["ruling_number"]
        sections = _redacted(split[number], requester_terms(texts[number], common))
        codes_current = row.get("codes_in_hts") == "all"
        cut = window_chunks if chunking == "windows" else ruling_chunks
        chunks = cut(
            number,
            date.fromisoformat(row["ruling_date"]),
            sections,
            codes_current=codes_current,
        )
        hits = [
            Refusal(number=number, kind=hit.kind, snippet=hit.snippet)
            for chunk in chunks
            for hit in personal_data_hits(chunk.text)
        ]
        if hits:
            refused.extend(hits)
            counts["refused_personal_data"] += 1
            continue
        counts["rulings_indexed"] += 1
        counts["unrecognized"] += not sections.recognized
        counts["codes_not_current"] += not codes_current
        for chunk in chunks:
            counts[f"chunks_{chunk.section}"] += 1
        documents.append(
            DocumentDraft(
                source="ruling",
                ref=number,
                ruling_date=date.fromisoformat(row["ruling_date"]),
                codes=_codes(row),
                codes_current=codes_current,
                title=sections.subject,
                url=RULING_URL.format(number=number),
                chunks=tuple(chunks),
            )
        )
    documents.extend(_hts_document(line) for line in hts)
    counts["hts_lines"] = len(hts)
    return Corpus(documents=tuple(documents), refused=tuple(refused), counts=dict(counts))
