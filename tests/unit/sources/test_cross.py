import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from tariff_classifier.sources.cross import RulingStore, fetch_ruling
from tariff_classifier.sources.http import FetchError, PoliteClient

from .fixtures import fast_client, ruling_payload, ruling_transport

NOW = datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)


def _now() -> datetime:
    return NOW


@pytest.fixture
def store(tmp_path: Path) -> RulingStore:
    return RulingStore(tmp_path / "cross")


def _client(payloads: dict[str, dict[str, Any]], calls: list[str]) -> PoliteClient:
    return fast_client(ruling_transport(payloads, calls))


def _fetch(client: PoliteClient, store: RulingStore, number: str) -> str:
    return fetch_ruling(client, store, number, found_via="seed", depth=0, now=_now)


def test_fetch_saves_envelope_without_url(store: RulingStore) -> None:
    calls: list[str] = []
    client = _client({"N300001": ruling_payload("N300001")}, calls)
    assert _fetch(client, store, "N300001") == "fetched"
    envelope = json.loads(store.path("N300001").read_text(encoding="utf-8"))
    assert "url" not in envelope["response"]
    assert envelope["found_via"] == "seed"
    assert envelope["depth"] == 0
    assert envelope["source_url"] == "https://rulings.cbp.gov/api/ruling/N300001"
    assert envelope["fetched_at"] == "2026-12-06T12:00:00+00:00"


def test_fetch_uses_cache(store: RulingStore) -> None:
    calls: list[str] = []
    client = _client({"N300001": ruling_payload("N300001")}, calls)
    _fetch(client, store, "N300001")
    assert _fetch(client, store, "N300001") == "cached"
    assert calls == ["N300001"]


def test_404_cached_as_not_found(store: RulingStore) -> None:
    calls: list[str] = []
    client = _client({}, calls)
    assert _fetch(client, store, "N999999") == "not_found"
    assert _fetch(client, store, "N999999") == "not_found"
    assert calls == ["N999999"]
    assert store.status("N999999") == "not_found"
    assert store.load_record("N999999") is None
    assert store.read("N999999")["found_via"] == "seed"


def test_corrupt_cache_file_is_refetched(store: RulingStore) -> None:
    store.path("N300001").parent.mkdir(parents=True)
    store.path("N300001").write_text("{trunc", encoding="utf-8")
    assert store.status("N300001") == "absent"
    calls: list[str] = []
    client = _client({"N300001": ruling_payload("N300001")}, calls)
    assert _fetch(client, store, "N300001") == "fetched"
    assert calls == ["N300001"]


def _record_for(store: RulingStore, payload: dict[str, Any]) -> Any:
    number = payload["rulingNumber"]
    _fetch(_client({number: payload}, []), store, number)
    return store.load_record(number)


def test_record_reads_tariff_from_text_when_field_empty(store: RulingStore) -> None:
    payload = ruling_payload(tariffs="", text="N300001\r\rTARIFF NO.: 8543.70.9860\r\rDear Sir:")
    record = _record_for(store, payload)
    assert record.tariff_source == "text"
    assert [code.digits for code in record.tariffs] == ["8543709860"]


def test_record_relations_any_shape(store: RulingStore) -> None:
    payload = ruling_payload(
        revoked_by=[{"rulingNumber": "H111111"}], modified_by=None, related=["N222222"]
    )
    record = _record_for(store, payload)
    assert record.revoked_by == ("H111111",)
    assert record.related == ("N222222",)
    assert record.modified_by == ()


def test_record_cites_from_text(store: RulingStore) -> None:
    payload = ruling_payload(text="N300001\rSee New York Ruling Letter N294311.")
    record = _record_for(store, payload)
    assert record.cites == ("N294311",)


def test_record_basic_fields(store: RulingStore) -> None:
    record = _record_for(store, ruling_payload("N300001", collection="NY"))
    assert record.ruling_number == "N300001"
    assert record.collection == "ny"
    assert record.ruling_date.isoformat() == "2025-03-04"
    assert record.found_via == "seed"
    assert record.depth == 0
    assert record.fetched_at == NOW


def test_raw_sha256_matches_file_bytes(store: RulingStore) -> None:
    record = _record_for(store, ruling_payload("N300001"))
    expected = hashlib.sha256(store.path("N300001").read_bytes()).hexdigest()
    assert record.raw_sha256 == expected


def test_files_written_with_lf_utf8(store: RulingStore) -> None:
    payload = ruling_payload(text="N300001\r\nRésumé line\r\n")
    _record_for(store, payload)
    raw = store.path("N300001").read_bytes()
    assert b"\r\n" not in raw
    assert "Résumé".encode() in raw


def test_numbers_lists_found_and_not_found(store: RulingStore) -> None:
    client = _client({"N300001": ruling_payload("N300001")}, [])
    _fetch(client, store, "N300001")
    _fetch(client, store, "N000404")
    assert store.numbers() == ["N000404", "N300001"]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": "temporarily unavailable"},
        ruling_payload("N300002"),
        ruling_payload("N300001", text=None) | {"text": ["paragraph"]},
    ],
)
def test_malformed_payload_is_not_cached(store: RulingStore, payload: dict[str, Any]) -> None:
    client = fast_client(ruling_transport({"N300001": payload}))
    with pytest.raises(FetchError):
        _fetch(client, store, "N300001")
    assert store.status("N300001") == "absent"
    assert store.numbers() == []


@pytest.mark.parametrize("content", ['{"fetched_at": "x"}', "{}", "[]"])
def test_wrong_shape_cache_file_counts_as_absent(store: RulingStore, content: str) -> None:
    store.root.mkdir(parents=True)
    store.path("N300001").write_text(content, encoding="utf-8")
    store.not_found_path("N300002").write_text(content, encoding="utf-8")
    assert store.status("N300001") == "absent"
    assert store.status("N300002") == "absent"
    assert store.load_record("N300001") is None
    calls: list[str] = []
    assert _fetch(_client({"N300001": ruling_payload("N300001")}, calls), store, "N300001") == (
        "fetched"
    )
