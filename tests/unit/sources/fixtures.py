"""Synthetic CROSS payloads and a mock transport. Invented names only; no real ruling text."""

from typing import Any

import httpx

from tariff_classifier.sources.http import PoliteClient

RULING_PATH_PREFIX = "/api/ruling/"


def ruling_payload(
    number: str = "N300001",
    *,
    collection: str = "ny",
    ruling_date: str | None = "2025-03-04T00:00:00",
    tariffs: str | None = "8507.60.0020",
    text: str | None = None,
    related: object = None,
    revoked_by: object = None,
    modified_by: object = None,
    revokes: object = None,
    modifies: object = None,
    operationally_revoked: bool = False,
) -> dict[str, Any]:
    """A CROSS `GET /api/ruling/{number}` response with the fields the code reads."""
    if text is None:
        text = f"{number}\r\rRe: Classification of a battery\r\rDear Example Importer LLC:\r"
    return {
        "rulingNumber": number,
        "collection": collection,
        "rulingDate": ruling_date,
        "subject": "The tariff classification of an example product",
        "tariffs": tariffs,
        "text": text,
        "url": "https://example-bucket.test/presigned?X-Signature=abc123",
        "relatedRulings": related,
        "revokedBy": revoked_by,
        "modifiedBy": modified_by,
        "revokes": revokes,
        "modifies": modifies,
        "operationallyRevoked": operationally_revoked,
    }


def ruling_transport(
    payloads: dict[str, dict[str, Any]], calls: list[str] | None = None
) -> httpx.MockTransport:
    """Serves payloads by ruling number; unknown numbers get CROSS's 404 text."""

    def handler(request: httpx.Request) -> httpx.Response:
        number = request.url.path.removeprefix(RULING_PATH_PREFIX)
        if calls is not None:
            calls.append(number)
        if number in payloads:
            return httpx.Response(200, json=payloads[number])
        return httpx.Response(404, text="Not Found")

    return httpx.MockTransport(handler)


def fast_client(transport: httpx.BaseTransport) -> PoliteClient:
    """A client with no throttle and no real sleeping, for tests."""
    return PoliteClient(transport=transport, min_interval_s=0.0, sleep=lambda seconds: None)
