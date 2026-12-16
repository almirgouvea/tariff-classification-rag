"""The HTS lookup the service uses: valid codes, and the description and duty rate of a code."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from tariff_classifier.domain.models import HTSCode
from tariff_classifier.errors import ConfigurationError
from tariff_classifier.hts_table import load_hts


def row(htsno: str, indent: int, description: str, general: str = "") -> dict[str, Any]:
    return {"htsno": htsno, "indent": str(indent), "description": description, "general": general}


CURRENT = [
    row("8501", 0, "Electric motors and generators"),
    row("", 1, "Of under 18.65 W:"),
    row("8501.10.20", 2, "Synchronous, valued not over $4 each", "6.7%"),
    row("8501.10.20.00", 3, "Other", ""),
    row("8501.10.40", 2, "Other", "4.4%"),
    row("8517", 0, "Telephone sets"),
    row("8517.62.00", 1, "Machines for the reception and transmission of data", "Free"),
]
BASIC_2025 = [*CURRENT, row("8517.69.99", 1, "Old line removed later", "Free")]


def write_hts(data_dir: Path) -> Path:
    hts = data_dir / "raw" / "hts"
    hts.mkdir(parents=True)
    (hts / "2026HTSRev23_ch85.json").write_text(json.dumps(CURRENT), encoding="utf-8")
    (hts / "hts_2025_basic.json").write_text(json.dumps(BASIC_2025), encoding="utf-8")
    (hts / "2026HTSRev23_releases.json").write_text("[]", encoding="utf-8")
    return hts


def test_entry_uses_own_rate_and_full_path(tmp_path: Path) -> None:
    write_hts(tmp_path)
    entry = load_hts(tmp_path).entry(HTSCode.parse("8501.10.40"))
    assert entry is not None
    assert entry.general_rate == "4.4%"
    assert entry.description == "Electric motors and generators > Of under 18.65 W: > Other"


def test_ten_digit_line_inherits_parent_rate(tmp_path: Path) -> None:
    write_hts(tmp_path)
    entry = load_hts(tmp_path).entry(HTSCode.parse("8501.10.20.00"))
    assert entry is not None
    assert entry.general_rate == "6.7%"
    assert entry.description.endswith("Synchronous, valued not over $4 each > Other")


def test_code_missing_from_current_release_has_no_entry(tmp_path: Path) -> None:
    write_hts(tmp_path)
    table = load_hts(tmp_path)
    assert "85176999" in table.codes
    assert table.entry(HTSCode.parse("8517.69.99")) is None


def test_load_hts_matches_previous_valid_codes(tmp_path: Path) -> None:
    hts = write_hts(tmp_path)
    table = load_hts(tmp_path)
    files = sorted([hts / "hts_2025_basic.json", hts / "2026HTSRev23_ch85.json"])
    listing = "".join(
        f"{path.name}:{hashlib.sha256(path.read_bytes()).hexdigest()}\n" for path in files
    )
    assert table.sha256 == hashlib.sha256(listing.encode("utf-8")).hexdigest()[:12]
    assert table.codes == frozenset({"85011020", "8501102000", "85011040", "85176200", "85176999"})


def test_no_hts_files_is_a_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="run fetch-hts first"):
        load_hts(tmp_path)
