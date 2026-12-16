"""The rag-agent factory with a scripted chat model, retriever and reader: no network (rule 6)."""

import json
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.callbacks import BaseCallbackHandler, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from pydantic import SecretStr

from tariff_classifier.config import Settings
from tariff_classifier.embeddings import EMBEDDINGS, EmbeddingSpec
from tariff_classifier.evaluation.registry import FactoryContext, make_rag_agent
from tariff_classifier.evaluation.runner import RunError
from tariff_classifier.rag import tracing
from tariff_classifier.retrieval.search import DEFAULT_SEARCH, SearchSpec
from tariff_classifier.retrieval.vector import RulingReader, Sources, StoredCollection
from tests.unit.agent.fakes import ScriptedChat, call, final

DB_URL = "postgresql://user:pg-LEAK-0@localhost:5432/customs"
ANTHROPIC = "sk-ant-LEAK-1"
LANGFUSE = "sk-lf-LEAK-2"
COLLECTION = "sections__voyage-4-large"
SPEC = EMBEDDINGS["voyage-4-large"]
STORED = StoredCollection(
    name=COLLECTION,
    chunking="sections",
    embedding_model=SPEC.model_id,
    dimensions=SPEC.dimensions,
    built_at=datetime(2026, 12, 15, tzinfo=UTC),
    inputs_sha256="a" * 64,
)


def _settings(*, anthropic: str | None = ANTHROPIC) -> Settings:
    return Settings(
        _env_file=None,
        database_url=DB_URL,
        anthropic_api_key=SecretStr(anthropic) if anthropic else None,
        voyage_api_key=SecretStr("al-LEAK-3"),
        langfuse_public_key="pk-lf-1",
        langfuse_secret_key=SecretStr(LANGFUSE),
    )


class FakeClient:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def shutdown(self) -> None:
        return None


class FakeHandler(BaseCallbackHandler):
    def __init__(self, *, public_key: str | None = None) -> None:
        self.public_key = public_key


@pytest.fixture(autouse=True)
def _no_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tracing, "Langfuse", FakeClient)
    monkeypatch.setattr(tracing, "RedactingCallbackHandler", FakeHandler)


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    hts = tmp_path / "data" / "raw" / "hts"
    hts.mkdir(parents=True)
    rows = [{"htsno": code} for code in ["8517", "8517.62.00", "8517.62.00.90"]]
    (hts / "hts_2025_basic.json").write_text(json.dumps(rows), encoding="utf-8")
    return tmp_path / "data"


class Fixed(BaseRetriever):
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        meta = {"ref": "N300001", "source": "ruling", "codes": ["8517.62.0090"], "chunk_id": 1}
        return [Document(page_content="a router", metadata=meta)]


def _open(opened: list[str]) -> Any:
    def open_fake(
        collection: str, sources: Sources, k: int, search: SearchSpec = DEFAULT_SEARCH
    ) -> tuple[BaseRetriever, StoredCollection, EmbeddingSpec]:
        opened.append(collection)
        return Fixed(), STORED, SPEC

    return open_fake


def _reader(collection: str) -> RulingReader:
    return lambda ref: []


def _chat(seen: list[str]) -> Any:
    def build(api_key: SecretStr) -> BaseChatModel:
        seen.append(api_key.get_secret_value())
        answer = {"code": "8517.62.0090", "rationale": "r", "cited_rulings": ["N300001"]}
        return ScriptedChat(
            replies=[call("search", "c1", query="router"), final(json.dumps(answer))]
        )

    return build


def _context(data_dir: Path, collection: str | None = COLLECTION) -> FactoryContext:
    return FactoryContext(
        data_dir, frozenset(), "20261216-120000-rag-agent-dev", "dev", collection=collection
    )


def test_rag_agent_factory_builds_with_fakes(data_dir: Path) -> None:
    keys: list[str] = []
    opened: list[str] = []
    factory = make_rag_agent(_settings, _chat(keys), _open(opened), _reader)
    built = factory(_context(data_dir))
    result = built.classify("a home router")
    assert keys == [ANTHROPIC] and opened == [COLLECTION]
    assert str(result.code) == "8517.62.0090" and result.cited_rulings == ("N300001",)
    assert result.steps == ("model", "search", "model")
    assert built.config["interface"] == "agent" and built.config["collection"] == COLLECTION
    assert "LEAK" not in json.dumps(built.config)
    built.close()


def test_rag_agent_needs_collection(data_dir: Path) -> None:
    factory = make_rag_agent(_settings, _chat([]), _open([]), _reader)
    with pytest.raises(RunError, match="rag-agent needs --collection"):
        factory(_context(data_dir, collection=None))


def test_rag_agent_missing_key_hides_secrets(data_dir: Path) -> None:
    opened: list[str] = []
    factory = make_rag_agent(lambda: _settings(anthropic=None), _chat([]), _open(opened), _reader)
    with pytest.raises(RunError) as excinfo:
        factory(_context(data_dir))
    assert "ANTHROPIC_API_KEY" in str(excinfo.value)
    assert opened == []  # no database connection before the keys are checked
    assert "LEAK" not in "".join(traceback.format_exception(excinfo.value))
