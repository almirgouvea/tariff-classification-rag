"""USITC HTS adapter: the current release of chapter 85, plus the yearly basic editions.

The HTS REST API has no revision parameter: it always serves the current release. So the
raw response, its release name and its hash are the provenance. The basic edition of each
year (published as a fixed-URL JSON file) lets each ruling be checked against the schedule
in force when it was issued, not only against today's.
"""

import json
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

from tariff_classifier.sources._files import json_bytes, write_atomic
from tariff_classifier.sources.http import FetchError, PoliteClient

RELEASES_URL = "https://hts.usitc.gov/reststop/releaseList"
EXPORT_URL = "https://hts.usitc.gov/reststop/exportList"
# "to=8549" stops at the 4-digit heading; the full upper bound returns every subheading.
EXPORT_PARAMS: dict[str, str] = {
    "from": "8501",
    "to": "8549.99.99.99",
    "format": "JSON",
    "styles": "false",
}
BASIC_EDITION_URL = (
    "https://www.usitc.gov/sites/default/files/tata/hts/hts_{year}_basic_edition_json.json"
)

_SAFE_RELEASE_NAME = re.compile(r"[A-Za-z0-9_-]+")
_ROW_LENGTHS = frozenset({8, 10})


class HtsSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    release_name: str
    release_start_date: date
    export_url: str
    fetched_at: datetime
    raw_sha256: str
    n_rows: int
    n_10_digit: int


class BasicEditionSnapshot(BaseModel):
    model_config = ConfigDict(frozen=True)

    year: int
    url: str
    last_modified: str | None
    fetched_at: datetime
    raw_sha256: str
    n_rows: int


def _get_json(
    client: PoliteClient, url: str, params: Mapping[str, str] | None = None
) -> tuple[httpx.Response, Any]:
    response = client.get(url, params=params)
    if response.status_code != 200:
        raise FetchError(f"GET {url}: HTTP {response.status_code}")
    try:
        return response, response.json()
    except ValueError:
        raise FetchError(f"GET {url}: response is not JSON") from None


def _require_rows(value: object, what: str) -> list[dict[str, Any]]:
    """A list of JSON objects, checked before anything is written to disk."""
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise FetchError(f"{what} is not a list of rows")
    return value


def _digits(htsno: object) -> str:
    return str(htsno or "").strip().replace(".", "")


def fetch_hts_chapter85(
    client: PoliteClient, raw_dir: Path, *, now: Callable[[], datetime]
) -> HtsSnapshot:
    """Fetch the release list and the chapter 85 export of the current release."""
    releases_response, releases_json = _get_json(client, RELEASES_URL)
    releases = _require_rows(releases_json, "HTS release list")
    current = next((r for r in releases if r.get("status") == "current"), None)
    if current is None:
        raise FetchError("HTS release list has no current release")
    name = str(current.get("name", ""))
    if not _SAFE_RELEASE_NAME.fullmatch(name):
        raise FetchError("HTS current release has an unexpected name")
    try:
        start = datetime.strptime(str(current.get("releaseStartDate")), "%m/%d/%Y").date()
    except ValueError:
        raise FetchError("HTS current release has no valid start date") from None

    export_response, rows_json = _get_json(client, EXPORT_URL, EXPORT_PARAMS)
    rows = _require_rows(rows_json, "HTS export")

    write_atomic(raw_dir / f"{name}_releases.json", releases_response.content)
    sha = write_atomic(raw_dir / f"{name}_ch85.json", export_response.content)
    return HtsSnapshot(
        release_name=name,
        release_start_date=start,
        export_url=str(httpx.URL(EXPORT_URL, params=EXPORT_PARAMS)),
        fetched_at=now(),
        raw_sha256=sha,
        n_rows=len(rows),
        n_10_digit=sum(1 for row in rows if len(_digits(row.get("htsno"))) == 10),
    )


def fetch_basic_edition(
    client: PoliteClient, raw_dir: Path, year: int, *, now: Callable[[], datetime]
) -> BasicEditionSnapshot:
    """Fetch the basic edition of `year` (all chapters) and keep the raw file."""
    url = BASIC_EDITION_URL.format(year=year)
    response, rows_json = _get_json(client, url)
    rows = _require_rows(rows_json, f"HTS basic edition {year}")
    sha = write_atomic(raw_dir / f"hts_{year}_basic.json", response.content)
    return BasicEditionSnapshot(
        year=year,
        url=url,
        last_modified=response.headers.get("Last-Modified"),
        fetched_at=now(),
        raw_sha256=sha,
        n_rows=len(rows),
    )


def load_hts_codes(path: Path, *, chapter: str = "85") -> frozenset[str]:
    """8- and 10-digit codes of `chapter` in a raw HTS file (export or basic edition)."""
    rows = json.loads(path.read_bytes())
    codes = set()
    for row in rows:
        digits = _digits(row.get("htsno") if isinstance(row, dict) else None)
        if digits.isdigit() and len(digits) in _ROW_LENGTHS and digits.startswith(chapter):
            codes.add(digits)
    return frozenset(codes)


def codes_valid_by_year(
    basic: Mapping[int, frozenset[str]], current: frozenset[str]
) -> dict[int, frozenset[str]]:
    """Codes valid at some point in each year.

    A schedule changes during the year, so a ruling from year Y may use a code that appears
    in Y's basic edition or only in a later revision. The next year's basic edition (or the
    current release, for the latest year) stands in for those later revisions.
    """
    return {year: codes | basic.get(year + 1, current) for year, codes in basic.items()}


def write_hts_manifest(
    current: HtsSnapshot, basic_editions: Sequence[BasicEditionSnapshot], path: Path
) -> None:
    data = {
        "current": current.model_dump(mode="json"),
        "basic_editions": [
            b.model_dump(mode="json") for b in sorted(basic_editions, key=lambda b: b.year)
        ],
    }
    write_atomic(path, json_bytes(data))
