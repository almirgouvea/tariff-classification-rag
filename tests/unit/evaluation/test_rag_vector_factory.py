"""The rag-vector factory with fake settings, retriever, model and Langfuse: no network (rule 6)."""

import json
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import psycopg
import pytest
from langchain_core.callbacks import BaseCallbackHandler, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig, RunnableLambda
from pydantic import BaseModel, SecretStr

from tariff_classifier.assembly import BuildOther
from tariff_classifier.config import ProviderSettings, Settings
from tariff_classifier.evaluation import registry
from tariff_classifier.evaluation.registry import (
    K_PROMPT,
    Classifier,
    FactoryContext,
    OpenRetriever,
    make_rag_vector,
    open_retriever,
)
from tariff_classifier.evaluation.runner import RunError, config_sha256
from tariff_classifier.ingestion.embedding import EMBEDDINGS, EmbeddingSpec
from tariff_classifier.rag import tracing
from tariff_classifier.rag.answer import RagAnswer
from tariff_classifier.rag.llm_only import StructuredModel
from tariff_classifier.rag.models import ModelSpec
from tariff_classifier.rag.prompt import rag_prompt_sha256
from tariff_classifier.retrieval.search import DEFAULT_SEARCH, SearchSpec
from tariff_classifier.retrieval.vector import Sources, StoredCollection

DB_URL = "postgresql://user:pg-LEAK-0@localhost:5432/customs"
ANTHROPIC = "sk-ant-LEAK-1"
LANGFUSE = "sk-lf-LEAK-2"
VOYAGE = "al-LEAK-3"
COLLECTION = "windows__voyage-4-large"
CONFIG_KEYS = {
    "model",
    "effort",
    "max_tokens",
    "structured_output",
    "prompt_sha256",
    "hts_sha256",
    "price_input_per_mtok",
    "price_output_per_mtok",
    "collection",
    "collection_inputs_sha256",
    "collection_built_at",
    "embedding_model",
    "query_price_per_mtok",
    "k",
    "sources",
}
TIMEOUT_KEYS = {"timeout_s", "max_retries", "embedding_timeout_s"}
BUILT = datetime(2026, 12, 15, 10, 0, 0, tzinfo=UTC)
VOYAGE_SPEC = EMBEDDINGS["voyage-4-large"]


def _stored(built_at: datetime = BUILT, spec: EmbeddingSpec = VOYAGE_SPEC) -> StoredCollection:
    return StoredCollection(
        name=COLLECTION,
        chunking="windows",
        embedding_model=spec.model_id,
        dimensions=spec.dimensions,
        built_at=built_at,
        inputs_sha256="a" * 64,
    )


def _settings(
    *, anthropic: str | None = ANTHROPIC, voyage: str | None = VOYAGE, langfuse: bool = True
) -> Settings:
    return Settings(
        _env_file=None,
        database_url=DB_URL,
        anthropic_api_key=SecretStr(anthropic) if anthropic else None,
        voyage_api_key=SecretStr(voyage) if voyage else None,
        langfuse_public_key="pk-lf-1" if langfuse else None,
        langfuse_secret_key=SecretStr(LANGFUSE) if langfuse else None,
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
        meta = {"ref": "N300001", "source": "ruling", "codes": ["8517.62.0090"]}
        return [Document(page_content="text", metadata=meta)]


def _fake_open(
    stored: StoredCollection,
    seen: list[tuple[str, Sources, int]] | None = None,
    searches: list[SearchSpec] | None = None,
) -> OpenRetriever:
    def open_fake(
        collection: str, sources: Sources, k: int, search: SearchSpec = DEFAULT_SEARCH
    ) -> tuple[BaseRetriever, StoredCollection, EmbeddingSpec]:
        if seen is not None:
            seen.append((collection, sources, k))
        if searches is not None:
            searches.append(search)
        return Fixed(), stored, VOYAGE_SPEC

    return open_fake


def _model(
    seen: list[Any] | None = None,
) -> Callable[[SecretStr, type[RagAnswer]], StructuredModel]:
    def build(api_key: SecretStr, schema: type[BaseModel] = RagAnswer) -> StructuredModel:
        assert schema is RagAnswer

        def answer(messages: list[BaseMessage], config: RunnableConfig) -> dict[str, Any]:
            if seen is not None:
                seen.append((api_key.get_secret_value(), config.get("metadata")))
            raw = AIMessage(
                content="",
                usage_metadata={"input_tokens": 100, "output_tokens": 200, "total_tokens": 300},
            )
            parsed = RagAnswer(code="8517.62.0090", rationale="r", cited_rulings=["N300001"])
            return {"raw": raw, "parsed": parsed, "parsing_error": None}

        return RunnableLambda(answer)

    return build


def _context(
    data_dir: Path, sources: Sources = "all", search: SearchSpec = DEFAULT_SEARCH
) -> FactoryContext:
    return FactoryContext(
        data_dir,
        frozenset(),
        "20261215-120000-rag-vector-dev",
        "dev",
        collection=COLLECTION,
        sources=sources,
        search=search,
    )


def _build(
    data_dir: Path,
    *,
    settings: Settings | None = None,
    stored: StoredCollection | None = None,
    sources: Sources = "all",
) -> Classifier:
    factory = make_rag_vector(
        lambda: settings or _settings(), _model(), _fake_open(stored or _stored())
    )
    return factory(_context(data_dir, sources))


def test_config_identifies_the_collection_and_holds_no_secret(data_dir: Path) -> None:
    c = _build(data_dir, sources="rulings")
    assert set(c.config) == CONFIG_KEYS | TIMEOUT_KEYS
    assert c.config["collection"] == COLLECTION
    assert c.config["collection_inputs_sha256"] == "a" * 64
    assert c.config["collection_built_at"] == BUILT.isoformat()
    assert c.config["embedding_model"] == VOYAGE_SPEC.model_id
    assert c.config["query_price_per_mtok"] == "0.12"
    assert c.config["k"] == "8" and K_PROMPT == 8
    assert c.config["sources"] == "rulings"
    assert c.config["prompt_sha256"] == rag_prompt_sha256()
    assert c.config["model"] == "claude-haiku-5-5"
    assert "LEAK" not in json.dumps(c.config)


def test_classifier_cites_retrieved_rulings_and_traces_the_collection(data_dir: Path) -> None:
    seen_open: list[tuple[str, Sources, int]] = []
    seen_model: list[Any] = []
    factory = make_rag_vector(_settings, _model(seen_model), _fake_open(_stored(), seen_open))
    result = factory(_context(data_dir, "rulings")).classify("a router")
    assert seen_open == [(COLLECTION, "rulings", 8)]
    assert str(result.code) == "8517.62.0090" and result.cited_rulings == ("N300001",)
    key, metadata = seen_model[0]
    assert key == ANTHROPIC
    assert metadata["langfuse_tags"] == ["rag-vector", "dev", COLLECTION]


def test_rebuilt_collection_changes_the_config(data_dir: Path) -> None:
    before = _build(data_dir).config
    after = _build(data_dir, stored=_stored(datetime(2026, 12, 16, tzinfo=UTC))).config
    assert before["collection_inputs_sha256"] == after["collection_inputs_sha256"]
    assert config_sha256(before) != config_sha256(after)


def test_missing_collection_in_the_context_refuses(data_dir: Path) -> None:
    factory = make_rag_vector(_settings, _model(), _fake_open(_stored()))
    context = FactoryContext(data_dir, frozenset(), "r", "dev")
    with pytest.raises(RunError, match="--collection"):
        factory(context)


def test_missing_anthropic_key_is_a_run_error_without_secrets(data_dir: Path) -> None:
    opened: list[tuple[str, Sources, int]] = []
    factory = make_rag_vector(
        lambda: _settings(anthropic=None), _model(), _fake_open(_stored(), opened)
    )
    with pytest.raises(RunError) as excinfo:
        factory(_context(data_dir))
    assert "ANTHROPIC_API_KEY" in str(excinfo.value)
    assert opened == []  # no database connection before the keys are checked
    assert "LEAK" not in "".join(traceback.format_exception(excinfo.value))


@contextmanager
def _fake_conn() -> Iterator[object]:
    yield object()


def test_missing_voyage_key_is_a_run_error_without_secrets(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(voyage=None)
    monkeypatch.setattr(registry, "connect_readonly", lambda url: _fake_conn())
    monkeypatch.setattr(registry, "read_collection", lambda conn, name: _stored())
    opener = partial(open_retriever, load_settings=lambda: settings)
    factory = make_rag_vector(lambda: settings, _model(), opener)
    with pytest.raises(RunError) as excinfo:
        factory(_context(data_dir))
    assert "VOYAGE_API_KEY" in str(excinfo.value)
    assert "LEAK" not in "".join(traceback.format_exception(excinfo.value))


def test_unreachable_database_is_a_run_error_without_secrets(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise psycopg.OperationalError(f"connection to {DB_URL} failed")

    monkeypatch.setattr(psycopg, "connect", refuse)
    opener = partial(open_retriever, load_settings=_settings)
    factory = make_rag_vector(_settings, _model(), opener)
    with pytest.raises(RunError) as excinfo:
        factory(_context(data_dir))
    assert "LEAK" not in "".join(traceback.format_exception(excinfo.value))


def test_database_error_after_connecting_is_a_run_error_without_secrets(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def denied(conn: object, name: str) -> StoredCollection:
        raise psycopg.errors.InsufficientPrivilege(f"permission denied for {DB_URL}")

    monkeypatch.setattr(registry, "connect_readonly", lambda url: _fake_conn())
    monkeypatch.setattr(registry, "read_collection", denied)
    opener = partial(open_retriever, load_settings=_settings)
    with pytest.raises(RunError) as excinfo:
        make_rag_vector(_settings, _model(), opener)(_context(data_dir))
    assert str(excinfo.value) == "database error (InsufficientPrivilege)"
    assert "LEAK" not in "".join(traceback.format_exception(excinfo.value))


def test_rag_vector_config_keeps_previous_keys_and_adds_timeouts(data_dir: Path) -> None:
    seen_model: list[Any] = []
    factory = make_rag_vector(_settings, _model(seen_model), _fake_open(_stored()))
    classifier = factory(_context(data_dir))
    classifier.classify("a router")
    # The stage-6 keys, plus the provider timeouts added in stage 8 (they change behavior).
    assert set(classifier.config) == CONFIG_KEYS | TIMEOUT_KEYS
    assert (classifier.config["timeout_s"], classifier.config["max_retries"]) == ("30.0", "2")
    assert seen_model[0][1]["langfuse_tags"] == ["rag-vector", "dev", COLLECTION]


def test_rag_vector_records_the_variant(data_dir: Path) -> None:
    searches: list[SearchSpec] = []
    seen_model: list[Any] = []
    hybrid = SearchSpec(search="hybrid", rerank="nvidia")
    factory = make_rag_vector(
        _settings, _model(seen_model), _fake_open(_stored(), searches=searches)
    )
    classifier = factory(_context(data_dir, search=hybrid))
    classifier.classify("a router")
    assert searches == [hybrid]
    assert classifier.config["search"] == "hybrid" and classifier.config["rerank"] == "nvidia"
    assert seen_model[0][1]["langfuse_tags"] == ["rag-vector", "dev", COLLECTION, "hybrid+nvidia"]


def test_missing_reranker_key_is_a_run_error_without_secrets(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings()  # no NVIDIA key; the others hold LEAK markers
    monkeypatch.setattr(registry, "connect_readonly", lambda url: _fake_conn())
    monkeypatch.setattr(registry, "read_collection", lambda conn, name: _stored())
    opener = partial(open_retriever, load_settings=lambda: settings)
    factory = make_rag_vector(lambda: settings, _model(), opener)
    with pytest.raises(RunError) as excinfo:
        factory(_context(data_dir, search=SearchSpec(rerank="nvidia")))
    assert "NVIDIA_API_KEY" in str(excinfo.value)
    assert "LEAK" not in "".join(traceback.format_exception(excinfo.value))


NEMOTRON = "nvidia/nemotron-3.5-lightning-30b-a3b"
NVIDIA = "nvapi-LEAK-4"


def _nvidia_model(
    seen: list[Any],
) -> BuildOther:
    def build(
        spec: ModelSpec, settings: ProviderSettings, schema: type[RagAnswer]
    ) -> StructuredModel:
        assert schema is RagAnswer
        seen.append(spec.model_id)
        return _model(seen)(SecretStr("unused"), schema)

    return build


def _never(api_key: SecretStr, schema: type[RagAnswer]) -> StructuredModel:
    raise AssertionError("the Anthropic model must not be built for a NVIDIA model")


def test_rag_vector_with_a_nvidia_model(data_dir: Path) -> None:
    seen: list[Any] = []
    settings = _settings(anthropic=None).model_copy(update={"nvidia_api_key": SecretStr(NVIDIA)})
    factory = make_rag_vector(
        lambda: settings, _never, _fake_open(_stored()), build_other=_nvidia_model(seen)
    )
    context = replace(_context(data_dir), model=NEMOTRON)
    classifier = factory(context)
    result = classifier.classify("a router")
    assert str(result.code) == "8517.62.0090"
    assert classifier.config["model"] == NEMOTRON and classifier.config["provider"] == "nvidia"
    assert seen[0] == NEMOTRON
    assert seen[1][1]["langfuse_tags"] == ["rag-vector", "dev", COLLECTION, NEMOTRON]
    assert "LEAK" not in json.dumps(classifier.config)


def test_nvidia_model_missing_key_is_a_run_error_without_secrets(data_dir: Path) -> None:
    opened: list[tuple[str, Sources, int]] = []
    factory = make_rag_vector(_settings, _model(), _fake_open(_stored(), opened))
    with pytest.raises(RunError) as excinfo:
        factory(replace(_context(data_dir), model=NEMOTRON))
    assert "NVIDIA_API_KEY" in str(excinfo.value)
    assert opened == []  # no database connection before the keys are checked
    assert "LEAK" not in "".join(traceback.format_exception(excinfo.value))


def test_nvidia_model_setup_error_is_a_run_error_without_secrets(data_dir: Path) -> None:
    def broken(spec: ModelSpec, settings: ProviderSettings, schema: type[RagAnswer]) -> Any:
        raise Exception("[401] Unauthorized\nkey nvapi-LEAK-4 was rejected")

    settings = _settings(anthropic=None).model_copy(update={"nvidia_api_key": SecretStr(NVIDIA)})
    factory = make_rag_vector(lambda: settings, _never, _fake_open(_stored()), build_other=broken)
    with pytest.raises(RunError) as excinfo:
        factory(replace(_context(data_dir), model=NEMOTRON))
    assert str(excinfo.value) == "model setup failed (Exception)"
    assert "LEAK" not in "".join(traceback.format_exception(excinfo.value))
