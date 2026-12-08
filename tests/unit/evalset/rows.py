"""Synthetic manifest rows for the evalset tests. Invented ruling numbers only."""

from tariff_classifier.sources.manifest import MANIFEST_COLUMNS

_DEFAULTS = {
    "ruling_number": "N300001",
    "collection": "ny",
    "ruling_date": "2025-05-02",
    "tariffs": "8504.40.9580",
    "tariff_source": "field",
    "n_tariffs": "1",
    "n_invalid_tariffs": "0",
    "kept": "true",
    "exclusion_reason": "",
    "operationally_revoked": "false",
    "found_via": "seed",
    "depth": "0",
    "codes_in_hts": "all",
    "codes_in_hts_ruling_year": "all",
    "raw_sha256": "0" * 64,
    "fetched_at": "2026-12-07T00:00:00+00:00",
}


def manifest_row(**overrides: str) -> dict[str, str]:
    """A full manifest row for a kept, valid chapter 85 ruling, with overrides applied."""
    row = {column: _DEFAULTS.get(column, "") for column in MANIFEST_COLUMNS}
    unknown = set(overrides) - set(MANIFEST_COLUMNS)
    if unknown:
        raise KeyError(f"not manifest columns: {sorted(unknown)}")
    row.update(overrides)
    return row
