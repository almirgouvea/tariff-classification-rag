"""The composition root, with a fake connection, model and embeddings (rule 6)."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig, RunnableLambda
from pydantic import BaseModel, SecretStr

from tariff_classifier.agent.prompt import agent_prompt_sha256, tools_sha256
from tariff_classifier.assembly import (
    agent_config,
    build_rag_classifier,
    make_classifier,
    rag_config,
)
from tariff_classifier.config import ProviderSettings
from tariff_classifier.embeddings import EMBEDDINGS, EmbeddingSpec
from tariff_classifier.errors import ConfigurationError
from tariff_classifier.hts_table import HtsTable, load_hts
from tariff_classifier.rag.answer import RagAnswer
from tariff_classifier.rag.models import DEFAULT_MODEL, MODELS, ModelSpec
from tariff_classifier.retrieval.search import DEFAULT_SEARCH
from tariff_classifier.retrieval.vector import StoredCollection

BUILT = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
STORED = StoredCollection(
    name="sections__voyage-4-large",
    chunking="sections",
    embedding_model="voyage-4-large",
    dimensions=2048,
    built_at=BUILT,
    inputs_sha256="b" * 64,
)


class FakeConn:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def execute(self, query: str, params: Any = None) -> "FakeConn":
        self.queries.append(query)
        return self

    def fetchall(self) -> list[tuple[Any, ...]]:
        return []  # no chunks found: the classifier still answers

    def fetchone(self) -> tuple[Any, ...]:
        s = STORED
        return (s.name, s.chunking, s.embedding_model, s.dimensions, s.built_at, s.inputs_sha256)


@contextmanager
def connect() -> Iterator[Any]:
    yield FakeConn()


class Fixed(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 2048 for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1] * 2048


def fake_model(key: SecretStr, schema: type[BaseModel]) -> Any:
    def answer(messages: list[BaseMessage], config: RunnableConfig) -> dict[str, Any]:
        raw = AIMessage(content="", response_metadata={"stop_reason": "end_turn"})
        return {"raw": raw, "parsed": None, "parsing_error": None}

    return RunnableLambda(answer)


def fake_embeddings(spec: EmbeddingSpec, settings: ProviderSettings) -> Embeddings:
    return Fixed()


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    hts = tmp_path / "raw" / "hts"
    hts.mkdir(parents=True)
    rows = [{"htsno": "8517.62.00", "indent": "0", "description": "Machines", "general": "Free"}]
    (hts / "2026HTSRev23_ch85.json").write_text(json.dumps(rows), encoding="utf-8")
    return tmp_path


def settings(anthropic: str | None = "sk-ant-LEAK") -> ProviderSettings:
    return ProviderSettings(
        _env_file=None,
        anthropic_api_key=SecretStr(anthropic) if anthropic else None,
        voyage_api_key=SecretStr("al-x"),
    )


def test_build_rag_classifier_wires_collection_model_and_hts(data_dir: Path) -> None:
    assembled = build_rag_classifier(
        settings(),
        connect=connect,
        data_dir=data_dir,
        collection=STORED.name,
        session_id="s",
        tags=["api"],
        build_model=fake_model,
        make_embeddings=fake_embeddings,
    )
    assert assembled.stored == STORED
    assert "85176200" in assembled.hts.codes
    assert assembled.config["collection"] == STORED.name
    assert assembled.config["embedding_model"] == "voyage-4-large"
    assert assembled.config["k"] == "8" and assembled.config["timeout_s"] == "30.0"
    assert assembled.config["embedding_timeout_s"] == "30.0"
    assert "LEAK" not in json.dumps(assembled.config)
    assert assembled.tracing is None


def test_missing_anthropic_key_is_configuration_error(data_dir: Path) -> None:
    with pytest.raises(ConfigurationError, match="ANTHROPIC_API_KEY is not set"):
        build_rag_classifier(
            settings(anthropic=None),
            connect=connect,
            data_dir=data_dir,
            collection=STORED.name,
            session_id="s",
            tags=["api"],
            build_model=fake_model,
            make_embeddings=fake_embeddings,
        )


def test_assembled_classifier_abstains_on_an_unreadable_answer(data_dir: Path) -> None:
    assembled = build_rag_classifier(
        settings(),
        connect=connect,
        data_dir=data_dir,
        collection=STORED.name,
        session_id="s",
        tags=["api"],
        build_model=fake_model,
        make_embeddings=fake_embeddings,
    )
    # The fake model returns no parsed answer: an abstention, not an exception.
    assert assembled.classifier.answer("a router").classification.abstain_reason == "unparsable"


def test_agent_config_identifies_the_run(data_dir: Path) -> None:
    config = agent_config(STORED, EMBEDDINGS["voyage-4-large"], load_hts(data_dir))
    assert config["prompt_sha256"] == agent_prompt_sha256()
    assert config["tools_sha256"] == tools_sha256()
    assert config["max_model_calls"] == "8" and config["max_tool_calls"] == "10"
    assert config["max_hts_lines"] == "40"
    assert config["get_ruling_requires_search"] == "true"
    assert config["interface"] == "agent"
    assert config["k"] == "8" and config["sources"] == "all"
    assert config["embedding_timeout_s"] == "30.0"
    assert config["collection"] == STORED.name and config["model"] == "claude-haiku-5-5"
    assert "LEAK" not in json.dumps(config)


class NoChunks(BaseRetriever):
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return []


TABLE = HtsTable(codes=frozenset({"8516710000"}), sha256="h")
VOYAGE = EMBEDDINGS["voyage-4-large"]
STAGE_9_CONFIG = {
    "model": "claude-haiku-5-5",
    "effort": "medium",
    "max_tokens": "4096",
    "structured_output": "json_schema",
    "prompt_sha256": "37a4d30f75f3",
    "hts_sha256": "h",
    "price_input_per_mtok": "0.1",
    "price_output_per_mtok": "0.5",
    "collection": "sections__voyage-4-large",
    "collection_inputs_sha256": "b" * 64,
    "collection_built_at": "2026-12-15T10:00:00+00:00",
    "embedding_model": "voyage-4-large",
    "query_price_per_mtok": "0.12",
    "k": "8",
    "sources": "all",
    "timeout_s": "30.0",
    "max_retries": "2",
    "embedding_timeout_s": "30.0",
}


def test_default_model_config_is_unchanged() -> None:
    default = rag_config(STORED, VOYAGE, TABLE, "all", DEFAULT_SEARCH)
    assert default == STAGE_9_CONFIG
    chosen = rag_config(STORED, VOYAGE, TABLE, "all", DEFAULT_SEARCH, MODELS[DEFAULT_MODEL])
    assert chosen == STAGE_9_CONFIG


def test_nvidia_model_config() -> None:
    config = rag_config(STORED, VOYAGE, TABLE, "all", DEFAULT_SEARCH, MODELS["qwen/qwen4-35b-a3b"])
    assert config["model"] == "qwen/qwen4-35b-a3b" and config["provider"] == "nvidia"
    assert config["price_note"] == "NVIDIA trial, free"
    assert config["price_input_per_mtok"] == "0.0" and config["price_output_per_mtok"] == "0.0"
    assert config["max_tokens"] == "16384" and config["timeout_s"] == "300.0"
    assert config["max_retries"] == "0" and config["effort"] == "provider default"
    assert config["structured_output"] == "response_format json_schema strict"
    assert config["prompt_sha256"] == "37a4d30f75f3"
    assert set(config) == set(STAGE_9_CONFIG) | {"provider", "price_note"}


def test_make_classifier_uses_build_other_for_nvidia() -> None:
    built: list[str] = []

    def never(key: SecretStr, schema: type[BaseModel]) -> Any:
        raise AssertionError("the Claude builder must not run for a NVIDIA model")

    def other(spec: ModelSpec, provider: ProviderSettings, schema: type[RagAnswer]) -> Any:
        built.append(spec.model_id)
        return fake_model(SecretStr("x"), schema)

    nvidia_only = ProviderSettings(_env_file=None, nvidia_api_key=SecretStr("nvapi-LEAK"))
    assembled = make_classifier(
        nvidia_only,
        NoChunks(),
        STORED,
        VOYAGE,
        TABLE,
        sources="all",
        search=DEFAULT_SEARCH,
        session_id="s",
        tags=["t"],
        build_model=never,
        model=MODELS["nvidia/nemotron-3.5-lightning-30b-a3b"],
        build_other=other,
    )
    assert built == ["nvidia/nemotron-3.5-lightning-30b-a3b"]
    assert assembled.config["provider"] == "nvidia"
    assert "LEAK" not in json.dumps(assembled.config)
