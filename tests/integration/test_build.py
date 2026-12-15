from datetime import UTC, datetime
from pathlib import Path

import psycopg
import pytest
from pydantic import SecretStr

from tariff_classifier.config import Settings
from tariff_classifier.ingestion.cli import main
from tests.unit.ingestion.fakes import HashEmbedding
from tests.unit.ingestion.test_cli import make_data

pytestmark = pytest.mark.integration

COLLECTION = "sections__nemotron-3.5-embed-1b"


def test_build_end_to_end(tmp_path: Path, database_url: str) -> None:
    data, evals = make_data(tmp_path, excluded=["N300002"])
    code = main(
        ["build", "--yes"],
        data_dir=data,
        evals_dir=evals,
        load_settings=lambda: Settings(
            _env_file=None, database_url=database_url, nvidia_api_key=SecretStr("nvapi-test")
        ),
        make_embeddings=lambda _spec, _settings: HashEmbedding(2048),
        now=lambda: datetime(2026, 12, 15, tzinfo=UTC),
    )
    assert code == 0
    with psycopg.connect(database_url) as conn:
        refs = [
            r[0]
            for r in conn.execute(
                "SELECT ref FROM rag.documents WHERE collection = %s AND source = 'ruling'",
                (COLLECTION,),
            )
        ]
        chunks = conn.execute(
            "SELECT count(*), min(vector_dims(embedding)) FROM rag.chunks WHERE collection = %s",
            (COLLECTION,),
        ).fetchone()
    assert refs == ["N300001"]
    assert chunks is not None and chunks[0] > 1 and chunks[1] == 2048
