from collections.abc import Sequence
from pathlib import Path

import pytest

from tariff_classifier.domain.models import HTSCode
from tariff_classifier.ingestion.corpus import (
    DocumentDraft,
    build_corpus,
    index_candidates,
    read_exclusions,
)
from tariff_classifier.ingestion.hts_lines import HtsLine
from tests.unit.ingestion.letters import letter

COLUMNS = [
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
]


def row(number: str, **overrides: str) -> dict[str, str]:
    values = dict.fromkeys(COLUMNS, "")
    values.update(
        ruling_number=number,
        collection="ny",
        ruling_date="2025-05-02",
        tariffs="8504.40.9580;9903.88.15",
        kept="true",
        operationally_revoked="false",
        codes_in_hts="all",
        codes_in_hts_ruling_year="all",
    )
    values.update(overrides)
    return values


def texts_for(*numbers: str) -> dict[str, str]:
    return {number: letter(sep="\r\r") for number in numbers}


def ruling_refs(documents: Sequence[DocumentDraft]) -> list[str]:
    return [d.ref for d in documents if d.source == "ruling"]


def test_excluded_and_linked_rulings_never_enter() -> None:
    rows = [
        row("N1"),
        row("N2"),
        row("N3", revokes="N2"),
        row("N4", modifies="N8;N2"),
        row("N5", kept="false"),
    ]
    corpus = build_corpus(rows, frozenset({"N2"}), texts_for("N1", "N2", "N3", "N4", "N5"), [])
    assert ruling_refs(corpus.documents) == ["N1"]
    assert corpus.counts["manifest_rows"] == 5
    assert corpus.counts["kept"] == 4
    assert corpus.counts["excluded"] == 1
    assert corpus.counts["revokes_or_modifies_excluded"] == 2
    assert corpus.counts["rulings_indexed"] == 1


def test_revoked_rulings_are_left_out() -> None:
    rows = [row("N1", revoked_by="N9"), row("N2", operationally_revoked="true")]
    assert build_corpus(rows, frozenset(), texts_for("N1", "N2"), []).counts["revoked"] == 2


def test_numbers_not_in_the_manifest_are_ignored() -> None:
    corpus = build_corpus([row("N1")], frozenset(), texts_for("N1", "N99"), [])
    assert {d.ref for d in corpus.documents} == {"N1"}


def test_missing_text_is_counted() -> None:
    corpus = build_corpus([row("N1"), row("N2")], frozenset(), texts_for("N1"), [])
    assert corpus.counts["missing_text"] == 1
    assert ruling_refs(corpus.documents) == ["N1"]


def test_ruling_document_fields() -> None:
    (doc,) = build_corpus([row("N1")], frozenset(), texts_for("N1"), []).documents
    assert doc.source == "ruling"
    assert doc.codes == ("8504.40.9580",)
    assert doc.codes_current is True
    assert doc.title == "The tariff classification of a desk charger from China"
    assert doc.url == "https://rulings.cbp.gov/ruling/N1"
    assert [c.section for c in doc.chunks] == ["description", "holding"]
    assert doc.chunks[0].text.startswith("Ruling N1 (2025-05-02). Subject: ")


def test_changed_codes_are_flagged() -> None:
    corpus = build_corpus([row("N1", codes_in_hts="some")], frozenset(), texts_for("N1"), [])
    assert corpus.documents[0].codes_current is False
    assert corpus.counts["codes_not_current"] == 1
    assert "Note: code no longer in the current HTS." in corpus.documents[0].chunks[0].text


def test_requester_brand_in_description_is_redacted() -> None:
    text = letter(
        sep="\r\r",
        description=(
            "The merchandise under consideration is the Acme desk charger with two USB ports, "
            "sold at retail in a white case."
        ),
    )
    corpus = build_corpus([row("N1")], frozenset(), {"N1": text}, [])
    every = " ".join(c.text for c in corpus.documents[0].chunks)
    assert "Acme" not in every
    assert "[requester]" in every


def test_a_leftover_name_refuses_the_whole_ruling() -> None:
    text = letter(
        sep="\r\r", analysis="As Mr. Doe explained, the device is a charger under heading 8504."
    )
    corpus = build_corpus(
        [row("N1"), row("N2")], frozenset(), {"N1": text, "N2": letter(sep="\r\r")}, []
    )
    assert ruling_refs(corpus.documents) == ["N2"]
    assert corpus.refused[0].number == "N1"
    assert corpus.refused[0].kind == "honorific_name"
    assert corpus.counts["refused_personal_data"] == 1


def test_section_counts() -> None:
    corpus = build_corpus([row("N1")], frozenset(), texts_for("N1"), [])
    assert corpus.counts["chunks_description"] == 1
    assert corpus.counts["chunks_analysis"] == 0
    assert corpus.counts["chunks_holding"] == 1
    assert corpus.counts["unrecognized"] == 0


def test_windows_chunking_counts_window_chunks() -> None:
    line = HtsLine(code=HTSCode.parse("8501102000"), text="HTS 8501.10.2000: motors", general="")
    sections = build_corpus([row("N1")], frozenset(), texts_for("N1"), [line])
    windows = build_corpus([row("N1")], frozenset(), texts_for("N1"), [line], chunking="windows")
    ruling = next(d for d in windows.documents if d.source == "ruling")
    assert {c.section for c in ruling.chunks} == {"window"}
    assert windows.counts["chunks_window"] == len(ruling.chunks) > 0
    assert windows.counts["chunks_description"] == 0
    assert sections.counts["chunks_window"] == 0
    hts = [d for d in windows.documents if d.source == "hts"]
    assert hts == [d for d in sections.documents if d.source == "hts"]


def test_hts_lines_become_documents() -> None:
    line = HtsLine(code=HTSCode.parse("8501102000"), text="HTS 8501.10.2000: motors", general="")
    corpus = build_corpus([], frozenset(), {}, [line])
    (doc,) = corpus.documents
    assert doc.source == "hts"
    assert doc.ref == "8501.10.2000"
    assert doc.codes == ("8501.10.2000",)
    assert doc.title == "HTS 8501.10.2000: motors"
    assert [(c.section, c.text) for c in doc.chunks] == [("hts_line", "HTS 8501.10.2000: motors")]
    assert corpus.counts["hts_lines"] == 1


def test_read_exclusions(tmp_path: Path) -> None:
    path = tmp_path / "index_exclusions.csv"
    path.write_text("ruling_number,reason\nN1,dev_case\nN2,twin_of:N1\n", encoding="utf-8")
    assert read_exclusions(path) == frozenset({"N1", "N2"})
    with pytest.raises(FileNotFoundError):
        read_exclusions(tmp_path / "missing.csv")


def test_index_candidates_match_select() -> None:
    rows = [
        row("N1"),
        row("N2"),
        row("N3", revokes="N2"),
        row("N4", modifies="N8;N2"),
        row("N5", kept="false"),
        row("N6", revoked_by="N9"),
        row("N7", operationally_revoked="true"),
        row("N8"),
    ]
    excluded = frozenset({"N2"})
    numbers = ["N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8"]
    corpus = build_corpus(rows, excluded, texts_for(*numbers), [])
    assert index_candidates(rows, excluded) == ruling_refs(corpus.documents) == ["N1", "N8"]
