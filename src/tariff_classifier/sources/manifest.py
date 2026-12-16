"""The committed record of a collection run: one CSV row per ruling, plus a coverage report.

Both are rebuilt from the local cache, so they always match what is on disk. They hold
numbers, dates, codes and links only: no subject, no ruling text, no seed file names,
because rulings name the people and companies who asked for them.
"""

import csv
import io
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from tariff_classifier.domain.models import HTSCode
from tariff_classifier.sources._files import write_atomic
from tariff_classifier.sources.collect import CollectConfig, exclusion_reason
from tariff_classifier.sources.cross import RulingRecord, RulingStore

MANIFEST_COLUMNS: tuple[str, ...] = (
    "ruling_number",
    "collection",
    "ruling_date",
    "tariffs",
    "tariff_source",
    "n_tariffs",
    "n_invalid_tariffs",
    "kept",
    "exclusion_reason",
    "operationally_revoked",
    "revoked_by",
    "modified_by",
    "revokes",
    "modifies",
    "related",
    "cites",
    "found_via",
    "depth",
    "codes_in_hts",
    "codes_in_hts_ruling_year",
    "raw_sha256",
    "fetched_at",
)

EXCLUSION_REASONS = ("collection", "date", "no_tariff", "chapter")

# What CROSS says about a ruling that the index selection depends on: a reproduction compares
# these against the committed manifest (the raw hash covers the whole cache file, fetch time
# included, so it always differs).
METADATA_COLUMNS: tuple[str, ...] = (
    "ruling_date",
    "tariffs",
    "operationally_revoked",
    "revoked_by",
    "modified_by",
    "revokes",
    "modifies",
)


def _bool(value: bool) -> str:
    return "true" if value else "false"


def _join(values: Iterable[str]) -> str:
    return ";".join(values)


def _is_valid_line(digits: str, valid: frozenset[str]) -> bool:
    return digits in valid or any(line.startswith(digits) for line in valid)


def _codes_in(codes: Sequence[HTSCode], valid: frozenset[str] | None, chapter: str) -> str:
    """all / some / none of the chapter's codes are valid lines; n/a if nothing to check.

    A code is valid if it is a line of `valid` or a prefix of one: the HTS may list a tariff
    line only at 10 digits (8518.22.0000), and a ruling may write it at 8 (8518.22.00).
    """
    in_chapter = [code.digits for code in codes if code.digits.startswith(chapter)]
    if not in_chapter or valid is None:
        return "n/a"
    found = sum(1 for digits in in_chapter if _is_valid_line(digits, valid))
    if found == len(in_chapter):
        return "all"
    return "none" if found == 0 else "some"


def metadata_fields(record: RulingRecord) -> dict[str, str]:
    """The METADATA_COLUMNS of a ruling, written as the manifest writes them."""
    return {
        "ruling_date": record.ruling_date.isoformat() if record.ruling_date else "",
        "tariffs": _join(str(code) for code in record.tariffs),
        "operationally_revoked": _bool(record.operationally_revoked),
        "revoked_by": _join(record.revoked_by),
        "modified_by": _join(record.modified_by),
        "revokes": _join(record.revokes),
        "modifies": _join(record.modifies),
    }


def _row(
    record: RulingRecord,
    config: CollectConfig,
    hts_codes: frozenset[str],
    codes_by_year: Mapping[int, frozenset[str]],
) -> dict[str, str]:
    reason = exclusion_reason(record, config)
    year = record.ruling_date.year if record.ruling_date else None
    return {
        "ruling_number": record.ruling_number,
        "collection": record.collection,
        **metadata_fields(record),
        "tariff_source": record.tariff_source,
        "n_tariffs": str(len(record.tariffs)),
        "n_invalid_tariffs": str(record.n_invalid_tariffs),
        "kept": _bool(reason is None),
        "exclusion_reason": reason or "",
        "related": _join(record.related),
        "cites": _join(record.cites),
        "found_via": record.found_via,
        "depth": str(record.depth),
        "codes_in_hts": _codes_in(record.tariffs, hts_codes, config.chapter),
        "codes_in_hts_ruling_year": _codes_in(
            record.tariffs, codes_by_year.get(year) if year else None, config.chapter
        ),
        "raw_sha256": record.raw_sha256,
        "fetched_at": record.fetched_at.isoformat(),
    }


def build_rows(
    store: RulingStore,
    config: CollectConfig,
    hts_codes: frozenset[str],
    codes_by_year: Mapping[int, frozenset[str]],
) -> list[dict[str, str]]:
    """One row per ruling on disk (found or not found), sorted by ruling number."""
    rows: list[dict[str, str]] = []
    for number in store.numbers():
        status = store.status(number)
        if status == "absent":  # unreadable file: the next collect run refetches it
            continue
        record = store.load_record(number)
        if record is not None:
            rows.append(_row(record, config, hts_codes, codes_by_year))
            continue
        envelope = store.read(number)
        row = dict.fromkeys(MANIFEST_COLUMNS, "")
        row.update(
            ruling_number=number,
            kept="false",
            exclusion_reason="not_found",
            found_via=str(envelope["found_via"]),
            depth=str(envelope["depth"]),
            fetched_at=str(envelope["fetched_at"]),
        )
        rows.append(row)
    return rows


def write_rulings_csv(rows: Sequence[Mapping[str, str]], path: Path) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_atomic(path, buffer.getvalue().encode())


def _headings(row: Mapping[str, str], chapter: str) -> set[str]:
    codes = [token.replace(".", "") for token in row["tariffs"].split(";") if token]
    return {digits[:4] for digits in codes if digits.startswith(chapter)}


def coverage_markdown(
    rows: Sequence[Mapping[str, str]],
    *,
    threshold: int = 5,
    chapter: str = "85",
    headings: Iterable[str] = (),
) -> str:
    """Funnel and per-heading counts. Headings with fewer than `threshold` kept rulings
    (including listed `headings` with none) are flagged LOW: they need manual searches."""
    reasons = Counter(row["exclusion_reason"] for row in rows)
    kept_rows = [row for row in rows if row["kept"] == "true"]
    lines = [
        "# Stage 1 coverage report",
        "",
        "Generated from the local cache by "
        "`uv run python -m tariff_classifier.sources coverage`. Do not edit by hand.",
        "",
        "## Funnel",
        "",
        "| Step | Rulings |",
        "| :---- | ----: |",
        f"| Total rulings checked | {len(rows)} |",
        f"| Not found | {reasons['not_found']} |",
        *(f"| Excluded: {reason} | {reasons[reason]} |" for reason in EXCLUSION_REASONS),
        f"| Kept | {len(kept_rows)} |",
        "",
        "## Kept rulings per heading",
        "",
        f"A ruling with codes in two headings counts once in each. `LOW` means fewer than "
        f"{threshold} kept rulings.",
        "",
        "| heading | kept | single_code | all_codes_valid_ruling_year | all_codes_in_hts "
        "| from_seed | via_citation | flag |",
        "| :---- | ----: | ----: | ----: | ----: | ----: | ----: | :---- |",
    ]
    by_heading: dict[str, list[Mapping[str, str]]] = {h: [] for h in headings}
    for row in kept_rows:
        for heading in _headings(row, chapter):
            by_heading.setdefault(heading, []).append(row)
    for heading in sorted(by_heading):
        group = by_heading[heading]
        from_seed = sum(1 for row in group if row["found_via"] == "seed")
        counts = [
            len(group),
            sum(1 for row in group if row["n_tariffs"] == "1"),
            sum(1 for row in group if row["codes_in_hts_ruling_year"] == "all"),
            sum(1 for row in group if row["codes_in_hts"] == "all"),
            from_seed,
            len(group) - from_seed,
        ]
        flag = "LOW" if len(group) < threshold else ""
        lines.append(f"| {heading} | " + " | ".join(map(str, counts)) + f" | {flag} |")
    return "\n".join(lines) + "\n"


def write_coverage(
    rows: Sequence[Mapping[str, str]],
    path: Path,
    *,
    threshold: int = 5,
    chapter: str = "85",
    headings: Iterable[str] = (),
) -> None:
    markdown = coverage_markdown(rows, threshold=threshold, chapter=chapter, headings=headings)
    write_atomic(path, markdown.encode())
