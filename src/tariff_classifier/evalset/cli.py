"""Command line for stage 2: `python -m tariff_classifier.evalset build`.

build reads the stage 1 manifest and ruling cache (no network), selects the cases, writes
evals/review.csv and local drafts for review, and, once every case is reviewed, publishes
evals/dev.jsonl, evals/test.jsonl and evals/index_exclusions.csv. Run it again after each
round of review: dropped cases get replacements, nothing else moves.
"""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from tariff_classifier.evalset.config import IN_SCOPE_TOTAL, OUT_OF_SCOPE_TOTAL, REQUESTER_CAP
from tariff_classifier.evalset.describe import (
    body_after_dear,
    description_problems,
    extract_description,
)
from tariff_classifier.evalset.pool import (
    Candidate,
    Kind,
    in_scope_candidates,
    out_of_scope_candidates,
    read_manifest,
)
from tariff_classifier.evalset.publish import (
    SOURCE_URL,
    PublishError,
    build_cases,
    exclusions_bytes,
    index_exclusions,
    jsonl_bytes,
    read_edit,
    with_index_support,
)
from tariff_classifier.evalset.redact import (
    common_words,
    leftover_terms,
    redact,
    requester_groups,
    requester_keys,
    requester_terms,
)
from tariff_classifier.evalset.review import ReviewError, ReviewRow, read_review, review_bytes
from tariff_classifier.evalset.select import SelectionError, cap_per_requester, select
from tariff_classifier.evalset.twins import twin_groups
from tariff_classifier.sources._files import write_atomic
from tariff_classifier.sources.cross import RulingStore


class _Paths:
    def __init__(self, data_dir: Path, evals_dir: Path) -> None:
        self.manifest = data_dir / "manifest" / "rulings.csv"
        self.cross = data_dir / "raw" / "cross"
        work = data_dir / "raw" / "evalset"
        self.drafts = work / "drafts.jsonl"
        self.edits = work / "edits"
        self.review = evals_dir / "review.csv"
        self.published = {
            "dev": evals_dir / "dev.jsonl",
            "test": evals_dir / "test.jsonl",
            "exclusions": evals_dir / "index_exclusions.csv",
        }


@dataclass(frozen=True)
class _Eligible:
    candidate: Candidate
    description: str
    terms: frozenset[str]


def _texts(store: RulingStore) -> dict[str, str]:
    texts = {}
    for number in store.numbers():
        try:
            text = store.read(number).get("response", {}).get("text")
        except KeyError:
            continue
        if isinstance(text, str) and text:
            texts[number] = text
    return texts


def _eligible(candidates: Sequence[Candidate], texts: Mapping[str, str]) -> dict[str, _Eligible]:
    """Candidates whose redacted description passes every check, by ruling number."""
    descriptions = {n: d for n, t in texts.items() if (d := extract_description(t)) is not None}
    common = common_words((d, requester_terms(texts[n])) for n, d in descriptions.items())
    eligible = {}
    for candidate in candidates:
        number = candidate.ruling_number
        if number not in descriptions:
            continue
        terms = requester_terms(texts[number], common)
        if not terms:  # fail closed: the publication gate would have nothing to check
            continue
        redacted = redact(descriptions[number], terms)
        if description_problems(redacted) or leftover_terms(redacted, terms):
            continue
        eligible[candidate.ruling_number] = _Eligible(candidate, redacted, terms)
    return eligible


def _select_all(
    eligible: Mapping[str, _Eligible],
    groups: Mapping[str, frozenset[str]],
    requesters: Mapping[str, frozenset[str]],
    existing: Sequence[ReviewRow],
    totals: Mapping[Kind, int],
    texts: Mapping[str, str],
) -> list[ReviewRow]:
    missing = sorted(r.ruling_number for r in existing if r.ruling_number not in texts)
    if missing:
        raise SelectionError(
            f"raw text missing in data/raw/cross (run collect-rulings): {', '.join(missing)}"
        )
    stray = sorted(
        r.ruling_number for r in existing if r.status != "drop" and r.ruling_number not in eligible
    )
    if stray:
        raise SelectionError(
            f"no longer candidates (data or extraction changed), mark them drop: {', '.join(stray)}"
        )
    rows: list[ReviewRow] = []
    for kind, total in totals.items():
        candidates = [e.candidate for e in eligible.values() if e.candidate.kind == kind]
        same_kind = [r for r in existing if r.kind == kind]
        rows += select(candidates, groups, total, same_kind, requesters)
    return rows


def _draft_text(row: ReviewRow, eligible: Mapping[str, _Eligible], edits: Path) -> str:
    edit = edits / f"{row.ruling_number}.txt"
    if row.status == "edit" and edit.exists():
        return read_edit(edit)
    return eligible[row.ruling_number].description


def _write_drafts(
    path: Path, rows: Sequence[ReviewRow], eligible: Mapping[str, _Eligible], edits: Path
) -> None:
    lines = []
    for row in rows:
        if row.status == "drop":
            continue
        record = {
            **row.model_dump(),
            "code": eligible[row.ruling_number].candidate.code,
            "source_url": SOURCE_URL.format(number=row.ruling_number),
            "description": _draft_text(row, eligible, edits),
        }
        lines.append(json.dumps(record, ensure_ascii=False) + "\n")
    write_atomic(path, "".join(lines).encode("utf-8"))


def _complete(rows: Sequence[ReviewRow], totals: Mapping[Kind, int]) -> bool:
    active = [r for r in rows if r.status != "drop"]
    counts = Counter(r.kind for r in active)
    return all(r.status in ("ok", "edit") for r in active) and all(
        counts[kind] == total for kind, total in totals.items()
    )


def _publish(
    paths: _Paths,
    rows: Sequence[ReviewRow],
    eligible: Mapping[str, _Eligible],
    groups: Mapping[str, frozenset[str]],
    manifest: Sequence[Mapping[str, str]],
) -> None:
    active = [r for r in rows if r.status != "drop"]
    missing = sorted(
        r.ruling_number
        for r in active
        if r.status == "edit" and not (paths.edits / f"{r.ruling_number}.txt").exists()
    )
    if missing:
        raise PublishError(f"no file in {paths.edits} for edited rulings: {', '.join(missing)}")
    cases = build_cases(
        rows,
        {n: e.candidate for n, e in eligible.items()},
        {r.ruling_number: _draft_text(r, eligible, paths.edits) for r in active},
        {n: e.terms for n, e in eligible.items()},
    )
    pairs = index_exclusions(cases, groups, manifest)
    cases = with_index_support(cases, manifest, {n for n, _ in pairs})
    for name in ("dev", "test"):
        write_atomic(paths.published[name], jsonl_bytes([c for c in cases if c.set == name]))
    write_atomic(paths.published["exclusions"], exclusions_bytes(pairs))


def _build(paths: _Paths, totals: Mapping[Kind, int], requester_cap: int) -> int:
    if not paths.manifest.exists():
        print(
            "data/manifest/rulings.csv is missing: run the stage 1 commands first", file=sys.stderr
        )
        return 2
    manifest = read_manifest(paths.manifest)
    texts = _texts(RulingStore(paths.cross))
    if not texts:
        print(f"no ruling texts in {paths.cross}: run collect-rulings first", file=sys.stderr)
        return 2
    candidates = in_scope_candidates(manifest) + out_of_scope_candidates(manifest)
    eligible = _eligible(candidates, texts)
    # Twins among the index (kept rulings) and among every candidate, out-of-scope included.
    compared = {r["ruling_number"] for r in manifest if r["kept"] == "true"} | set(eligible)
    groups = twin_groups({n: body_after_dear(t) for n, t in texts.items() if n in compared})
    requesters = requester_groups(
        {n: requester_keys(texts[n], e.terms) for n, e in eligible.items()}
    )
    pool = cap_per_requester(
        [e.candidate for e in eligible.values()], requesters, groups, requester_cap
    )
    eligible = {c.ruling_number: eligible[c.ruling_number] for c in pool}
    try:
        rows = _select_all(eligible, groups, requesters, read_review(paths.review), totals, texts)
        write_atomic(paths.review, review_bytes(rows))
        _write_drafts(paths.drafts, rows, eligible, paths.edits)
        counts = Counter((r.kind, r.status) for r in rows)
        print(" ".join(f"{kind}/{status}={n}" for (kind, status), n in sorted(counts.items())))
        if _complete(rows, totals):
            _publish(paths, rows, eligible, groups, manifest)
            print(f"published: {', '.join(str(p) for p in paths.published.values())}")
        else:
            stale = [p for p in paths.published.values() if p.exists()]
            for path in stale:
                path.unlink()
            if stale:
                print("review is not complete: removed the previously published files")
            print(f"review {paths.review} (drafts: {paths.drafts}) and run build again")
    except (SelectionError, ReviewError, PublishError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    data_dir: Path = Path("data"),
    evals_dir: Path = Path("evals"),
    in_scope_total: int = IN_SCOPE_TOTAL,
    out_of_scope_total: int = OUT_OF_SCOPE_TOTAL,
    requester_cap: int = REQUESTER_CAP,
) -> int:
    parser = argparse.ArgumentParser(prog="python -m tariff_classifier.evalset")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="select, draft for review, and publish when reviewed")
    parser.parse_args(argv)
    totals: dict[Kind, int] = {"in_scope": in_scope_total, "out_of_scope": out_of_scope_total}
    return _build(_Paths(data_dir, evals_dir), totals, requester_cap)
