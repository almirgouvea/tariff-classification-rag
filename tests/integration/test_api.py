"""The service end to end on the compose database, through the read-only role (no keys).

The model and the embeddings are fakes (rule 6); the pool, the role, the read-only check, the
search SQL and the HTTP layer are real.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tariff_classifier.api.app import create_app
from tariff_classifier.api.service import load_service
from tariff_classifier.errors import ConfigurationError
from tests.integration.service_setup import BUILD, COLLECTION, settings

pytestmark = pytest.mark.integration


def test_classify_end_to_end_through_reader_role(reader: str, data_dir: Path) -> None:
    app = create_app(lambda: load_service(settings(reader), data_dir, build=BUILD))
    with TestClient(app) as client:
        response = client.post("/classify", json={"description": "a laptop charger"})
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == "8504.40.95"
    assert body["hts"] == {"description": "Electrical transformers > Other", "general_rate": "Free"}
    [citation] = body["citations"]
    assert citation["ruling"] == "N300001"
    assert citation["passages"] == ["A charger for laptops converts AC to DC."]


def test_health_reads_collection_through_reader(reader: str, data_dir: Path) -> None:
    app = create_app(lambda: load_service(settings(reader), data_dir, build=BUILD))
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["collection"] == COLLECTION


def test_service_refuses_superuser_url(database_url: str, reader: str, data_dir: Path) -> None:
    with pytest.raises(ConfigurationError, match="needs a read-only database role"):
        load_service(settings(database_url), data_dir, build=BUILD)
