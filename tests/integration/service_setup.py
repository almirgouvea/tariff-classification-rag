"""The service on the compose database through the read-only role: shared by the API and MCP tests.

The model and the embeddings are fakes (rule 6); the pool, the role and the search SQL are real.
"""

from functools import partial
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda
from psycopg import conninfo
from pydantic import BaseModel, SecretStr

from tariff_classifier.assembly import build_rag_classifier
from tariff_classifier.config import ProviderSettings, ServiceSettings
from tariff_classifier.embeddings import EmbeddingSpec
from tariff_classifier.ingestion.store import READER_ROLE
from tariff_classifier.rag.answer import RagAnswer
from tests.integration.test_retrieval import hts, ruling
from tests.unit.ingestion.fakes import HashEmbedding

COLLECTION = "api_test__voyage-4-large"
PASSWORD = "reader-local-only"
DIMS = 2048
DOCS = (
    ruling("N300001", "8504.40.9580", "A charger for laptops converts AC to DC."),
    hts("8504.40.95", "HTS 8504.40.95: Static converters > Other"),
)


def reader_url(admin_url: str) -> str:
    params = conninfo.conninfo_to_dict(admin_url)
    params.update(user=READER_ROLE, password=PASSWORD)
    return conninfo.make_conninfo(**{k: str(v) for k, v in params.items() if v is not None})


def fake_model(key: SecretStr, schema: type[BaseModel]) -> Any:
    parsed = RagAnswer(code="8504.40.95", rationale="A converter.", cited_rulings=["N300001"])
    raw = AIMessage(
        content="",
        usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
        response_metadata={"stop_reason": "end_turn"},
    )

    def answer(messages: list[BaseMessage], config: RunnableConfig) -> dict[str, Any]:
        return {"raw": raw, "parsed": parsed, "parsing_error": None}

    return RunnableLambda(answer)


def fake_embeddings(spec: EmbeddingSpec, settings: ProviderSettings) -> HashEmbedding:
    return HashEmbedding(DIMS)


def settings(url: str) -> ServiceSettings:
    return ServiceSettings(
        _env_file=None,
        reader_database_url=SecretStr(url),
        service_collection=COLLECTION,
        anthropic_api_key=SecretStr("sk-ant-fake"),
    )


BUILD = partial(build_rag_classifier, build_model=fake_model, make_embeddings=fake_embeddings)
