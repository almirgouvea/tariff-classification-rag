"""CBP CROSS adapter: fetch one ruling by number and keep the raw response in an on-disk cache.

Only `GET /api/ruling/{number}` is used. Search, export and bulk download sit behind
reCAPTCHA and are never called. The cache makes every run resumable and keeps raw ruling
text (which names requesters) local: it lives under data/raw/, which git ignores.
"""

import json
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from tariff_classifier.domain.models import HTSCode
from tariff_classifier.sources._files import json_bytes, sha256_hex, write_atomic
from tariff_classifier.sources.http import FetchError, PoliteClient
from tariff_classifier.sources.ruling_ids import extract_cited_ids, ids_in_relation, parse_tariffs

RULING_URL = "https://rulings.cbp.gov/api/ruling/{number}"

# Presigned S3 links expire and carry signatures; they are never stored.
_DROPPED_FIELDS = frozenset({"url"})

CacheStatus = Literal["cached", "not_found", "absent"]
FetchOutcome = Literal["cached", "fetched", "not_found"]


class RulingRecord(BaseModel):
    """What later stages need from a cached ruling. No subject and no text: those stay raw."""

    model_config = ConfigDict(frozen=True)

    ruling_number: str
    collection: str
    ruling_date: date | None
    tariffs: tuple[HTSCode, ...]
    tariff_source: str
    n_invalid_tariffs: int
    operationally_revoked: bool
    revoked_by: tuple[str, ...]
    modified_by: tuple[str, ...]
    revokes: tuple[str, ...]
    modifies: tuple[str, ...]
    related: tuple[str, ...]
    cites: tuple[str, ...]
    found_via: str
    depth: int
    fetched_at: datetime
    raw_sha256: str


_ENVELOPE_KEYS = ("fetched_at", "source_url", "found_via", "depth")


def _load_json(path: Path) -> tuple[dict[str, Any], bytes] | None:
    """The JSON object in a file and its bytes, or None if missing, truncated or not an object."""
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, ValueError):
        return None
    return (value, raw) if isinstance(value, dict) else None


def _load_envelope(path: Path) -> tuple[dict[str, Any], bytes] | None:
    """A cache envelope with every envelope key, or None. Wrong-shape files count as absent."""
    loaded = _load_json(path)
    if loaded is None or not all(key in loaded[0] for key in _ENVELOPE_KEYS):
        return None
    return loaded


def validate_payload(number: str, payload: object) -> dict[str, Any]:
    """Check a CROSS response before it is cached; a bad payload must never be cached.

    Raises FetchError unless the payload is an object for the requested ruling, with text
    that is a string (or absent).
    """
    if not isinstance(payload, dict):
        raise FetchError(f"ruling {number}: response is not a JSON object")
    if str(payload.get("rulingNumber", "")).upper() != number.upper():
        raise FetchError(f"ruling {number}: response is for a different or missing ruling")
    if not isinstance(payload.get("text") or "", str):
        raise FetchError(f"ruling {number}: response text is not a string")
    return payload


class RulingStore:
    """One JSON envelope per ruling: `{number}.json`, or `{number}.404.json` if CROSS has none."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def path(self, number: str) -> Path:
        return self.root / f"{number}.json"

    def not_found_path(self, number: str) -> Path:
        return self.root / f"{number}.404.json"

    def status(self, number: str) -> CacheStatus:
        """Unreadable or wrong-shape files count as absent, so the next run refetches them."""
        if self.load_record(number) is not None:
            return "cached"
        if _load_envelope(self.not_found_path(number)) is not None:
            return "not_found"
        return "absent"

    def read(self, number: str) -> dict[str, Any]:
        """The envelope for a cached or not-found ruling. KeyError if neither is on disk."""
        for path in (self.path(number), self.not_found_path(number)):
            loaded = _load_envelope(path)
            if loaded is not None:
                return loaded[0]
        raise KeyError(number)

    def _envelope(
        self, number: str, *, fetched_at: datetime, found_via: str, depth: int
    ) -> dict[str, Any]:
        return {
            "fetched_at": fetched_at.isoformat(),
            "source_url": RULING_URL.format(number=number),
            "found_via": found_via,
            "depth": depth,
        }

    def write(
        self,
        number: str,
        response: dict[str, Any],
        *,
        fetched_at: datetime,
        found_via: str,
        depth: int,
    ) -> None:
        envelope = self._envelope(number, fetched_at=fetched_at, found_via=found_via, depth=depth)
        envelope["response"] = {k: v for k, v in response.items() if k not in _DROPPED_FIELDS}
        write_atomic(self.path(number), json_bytes(envelope))

    def write_not_found(
        self, number: str, *, fetched_at: datetime, found_via: str, depth: int
    ) -> None:
        envelope = self._envelope(number, fetched_at=fetched_at, found_via=found_via, depth=depth)
        write_atomic(self.not_found_path(number), json_bytes(envelope))

    def numbers(self) -> list[str]:
        """Every ruling number with a found or not-found file, sorted."""
        if not self.root.is_dir():
            return []
        names = {
            p.name.removesuffix(".json").removesuffix(".404") for p in self.root.glob("*.json")
        }
        return sorted(names)

    def load_record(self, number: str) -> RulingRecord | None:
        """The parsed record, or None if the ruling is not found, not cached or unreadable."""
        loaded = _load_envelope(self.path(number))
        if loaded is None:
            return None
        envelope, raw = loaded
        try:
            validate_payload(number, envelope.get("response"))
            return record_from_envelope(envelope, raw)
        except (FetchError, KeyError, TypeError, ValueError, ValidationError):
            return None


def fetch_ruling(
    client: PoliteClient,
    store: RulingStore,
    number: str,
    *,
    found_via: str,
    depth: int,
    now: Callable[[], datetime],
) -> FetchOutcome:
    """Fetch a ruling into the store unless it is already there (found or not found)."""
    status = store.status(number)
    if status != "absent":
        return status
    response = client.get(RULING_URL.format(number=number))
    if response.status_code == 404:
        store.write_not_found(number, fetched_at=now(), found_via=found_via, depth=depth)
        return "not_found"
    if response.status_code != 200:
        raise FetchError(f"ruling {number}: unexpected HTTP {response.status_code}")
    try:
        payload = validate_payload(number, response.json())
    except ValueError:
        raise FetchError(f"ruling {number}: response is not JSON") from None
    store.write(number, payload, fetched_at=now(), found_via=found_via, depth=depth)
    return "fetched"


def _as_text(value: object) -> str | None:
    """The `tariffs` field is documented as a string; accept a list defensively."""
    if value is None:
        return None
    if isinstance(value, list):
        return ",".join(str(item) for item in value)
    return str(value)


def _parse_date(value: object) -> date | None:
    """CROSS dates look like '2025-03-04T00:00:00'. None if absent or malformed."""
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def _relation(value: object, self_id: str) -> tuple[str, ...]:
    return tuple(sorted(ids_in_relation(value) - {self_id}))


def record_from_envelope(envelope: dict[str, Any], raw_bytes: bytes) -> RulingRecord:
    response: dict[str, Any] = envelope["response"]
    number = str(response["rulingNumber"])
    text = response.get("text") or ""
    tariffs = parse_tariffs(_as_text(response.get("tariffs")), text)
    return RulingRecord(
        ruling_number=number,
        collection=str(response.get("collection") or "").lower(),
        ruling_date=_parse_date(response.get("rulingDate")),
        tariffs=tariffs.codes,
        tariff_source=tariffs.source,
        n_invalid_tariffs=tariffs.n_invalid,
        operationally_revoked=bool(response.get("operationallyRevoked")),
        revoked_by=_relation(response.get("revokedBy"), number),
        modified_by=_relation(response.get("modifiedBy"), number),
        revokes=_relation(response.get("revokes"), number),
        modifies=_relation(response.get("modifies"), number),
        related=_relation(response.get("relatedRulings"), number),
        cites=tuple(sorted(extract_cited_ids(text, number))),
        found_via=envelope["found_via"],
        depth=envelope["depth"],
        fetched_at=datetime.fromisoformat(envelope["fetched_at"]),
        raw_sha256=sha256_hex(raw_bytes),
    )
