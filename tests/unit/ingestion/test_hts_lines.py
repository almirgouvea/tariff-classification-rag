import json
from pathlib import Path
from typing import Any

from tariff_classifier.ingestion.hts_lines import hts_lines, load_hts_lines

ROWS: list[dict[str, Any]] = [
    {
        "htsno": "8501",
        "indent": "0",
        "description": "Electric motors and generators (excluding generating sets):",
        "superior": None,
        "general": "",
    },
    {
        "htsno": "8501.10",
        "indent": "1",
        "description": "Motors of an output not exceeding 37.5 W:",
        "superior": None,
        "general": "",
    },
    {
        "htsno": "",
        "indent": "2",
        "description": "Of under 18.65 W:",
        "superior": "true",
        "general": "",
    },
    {
        "htsno": "8501.10.20.00",
        "indent": "3",
        "description": "Synchronous, valued not over $4 each",
        "superior": None,
        "general": "6.7%",
    },
    {
        "htsno": "8501.10.40",
        "indent": "3",
        "description": "Other",
        "superior": None,
        "general": "4.4%",
    },
    {"htsno": "", "indent": "4", "description": "DC:", "superior": "true", "general": ""},
    {
        "htsno": "8501.10.40.40",
        "indent": "5",
        "description": "Brushless",
        "superior": None,
        "general": "",
    },
    {
        "htsno": "8501.10.60",
        "indent": "2",
        "description": "Of 18.65 W or more  but not exceeding 37.5 W",
        "superior": None,
        "general": "2.8%",
    },
    {
        "htsno": "8471.30.01.00",
        "indent": "1",
        "description": "Portable machines",
        "superior": None,
        "general": "Free",
    },
]


def test_ten_digit_line_carries_its_full_path() -> None:
    first = hts_lines(ROWS)[0]
    assert str(first.code) == "8501.10.2000"
    assert first.text == (
        "HTS 8501.10.2000: 8501 Electric motors and generators (excluding generating sets): > "
        "8501.10 Motors of an output not exceeding 37.5 W: > Of under 18.65 W: > "
        "8501.10.20.00 Synchronous, valued not over $4 each"
    )
    assert first.general == "6.7%"


def test_unnumbered_group_rows_stay_in_the_path() -> None:
    brushless = next(line for line in hts_lines(ROWS) if str(line.code) == "8501.10.4040")
    assert "> 8501.10.40 Other > DC: > 8501.10.40.40 Brushless" in brushless.text
    assert "Of under 18.65 W:" in brushless.text


def test_a_sibling_at_a_lower_indent_drops_the_deeper_path() -> None:
    leaf = next(line for line in hts_lines(ROWS) if str(line.code) == "8501.10.60")
    assert "Of under 18.65 W" not in leaf.text
    assert leaf.text.endswith("8501.10.60 Of 18.65 W or more but not exceeding 37.5 W")


def test_leaf_eight_digit_line_is_emitted_and_parents_are_not() -> None:
    assert [str(line.code) for line in hts_lines(ROWS)] == [
        "8501.10.2000",
        "8501.10.4040",
        "8501.10.60",
    ]


def test_other_chapters_are_ignored() -> None:
    assert all(str(line.code).startswith("85") for line in hts_lines(ROWS))


def test_load_reads_a_raw_export(tmp_path: Path) -> None:
    path = tmp_path / "ch85.json"
    path.write_text(json.dumps(ROWS), encoding="utf-8")
    assert len(load_hts_lines(path)) == 3
