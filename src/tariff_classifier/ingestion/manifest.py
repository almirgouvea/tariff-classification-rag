"""The committed record of one index build: input hashes, counts and cost, never text."""

import hashlib
import json
from datetime import datetime
from importlib.resources import files
from pathlib import Path

from pydantic import BaseModel, ConfigDict

# The code that decides what the chunks say: splitting, chunking, HTS lines, the personal-data
# detectors, selection and redaction. A change to any of them changes the index.
CHUNKING_CODE = (
    ("tariff_classifier.ingestion", "rulings.py"),
    ("tariff_classifier.ingestion", "chunking.py"),
    ("tariff_classifier.ingestion", "windows.py"),
    ("tariff_classifier.ingestion", "hts_lines.py"),
    ("tariff_classifier.ingestion", "personal.py"),
    ("tariff_classifier.ingestion", "corpus.py"),
    ("tariff_classifier.evalset", "redact.py"),
    ("tariff_classifier", "tokens.py"),
)


class IndexManifest(BaseModel):
    model_config = ConfigDict(frozen=True)

    collection: str
    chunking: str
    embedding_model: str
    model_id: str
    dimensions: int
    rulings_manifest_sha256: str
    hts_file: str
    hts_sha256: str
    exclusions_sha256: str
    chunking_code_sha256: str
    inputs_sha256: str
    counts: dict[str, int]
    estimated_tokens: int
    cost_usd: float
    price_checked_on: str
    duration_s: float
    built_at: datetime
    rulings: list[str]


def chunking_code_sha256() -> str:
    digest = hashlib.sha256()
    for package, name in CHUNKING_CODE:
        digest.update(files(package).joinpath(name).read_bytes())
    return digest.hexdigest()


def inputs_sha256(*parts: str) -> str:
    """One hash for everything that decides the index content."""
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def write_manifest(path: Path, manifest: IndexManifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest.model_dump(mode="json"), sort_keys=True, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
