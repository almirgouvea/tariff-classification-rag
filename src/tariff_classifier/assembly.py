"""The composition root: the vector RAG classifier and the agent, built alike for every caller.

The evaluation (`evaluation/registry.py`) and the service (`api/`) both build the classifier
here, so a run "through the API" measures the same system as a direct run. The caller decides
how to connect (a plain read-only connection, or a pool) and how to report errors; this module
raises `ConfigurationError` (and passes `RetrievalError` through), never a provider's text.

It must not import `evaluation`, `ingestion`, `sources` or `evalset`
(tests/unit/test_import_boundaries.py).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import psycopg
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from pydantic import SecretStr

from tariff_classifier.agent.classifier import MAX_MODEL_CALLS, AgentClassifier
from tariff_classifier.agent.prompt import agent_prompt_sha256, tools_sha256
from tariff_classifier.agent.tools import MAX_HTS_LINES, MAX_TOOL_CALLS
from tariff_classifier.config import ProviderSettings
from tariff_classifier.embeddings import (
    VOYAGE_TIMEOUT_S,
    EmbeddingSpec,
    build_embeddings,
    spec_for_model_id,
)
from tariff_classifier.errors import ConfigurationError
from tariff_classifier.hts_table import HtsTable, load_hts
from tariff_classifier.rag.answer import RagAnswer
from tariff_classifier.rag.llm_only import (
    MODEL,
    StructuredModel,
    build_chat_model,
    build_structured_model,
)
from tariff_classifier.rag.models import DEFAULT_MODEL, MODELS, ModelSpec, build_nvidia_model
from tariff_classifier.rag.pricing import PRICES
from tariff_classifier.rag.prompt import rag_prompt_sha256
from tariff_classifier.rag.tracing import Tracing, langfuse_tracing
from tariff_classifier.rag.vector_rag import VectorRagClassifier
from tariff_classifier.retrieval.rerank import RERANK_PRICES, build_reranker
from tariff_classifier.retrieval.search import (
    DEFAULT_SEARCH,
    SearchSpec,
    compose_retriever,
    search_config,
)
from tariff_classifier.retrieval.vector import (
    Connect,
    RulingReader,
    Sources,
    StoredCollection,
    read_collection,
)

K_PROMPT: Final = 8  # chunks in the prompt (the selection metric is hit@8)

MakeEmbeddings = Callable[[EmbeddingSpec, ProviderSettings], Embeddings]
BuildModel = Callable[[SecretStr, type[RagAnswer]], StructuredModel]
ReadCollection = Callable[[psycopg.Connection, str], StoredCollection]
BuildChat = Callable[[SecretStr], BaseChatModel]
BuildOther = Callable[[ModelSpec, ProviderSettings, type[RagAnswer]], StructuredModel]


def open_retriever(
    settings: ProviderSettings,
    connect: Connect,
    collection: str,
    sources: Sources,
    k: int,
    search: SearchSpec = DEFAULT_SEARCH,
    *,
    make_embeddings: MakeEmbeddings = build_embeddings,
    read: ReadCollection = read_collection,
) -> tuple[BaseRetriever, StoredCollection, EmbeddingSpec]:
    """A retriever over `collection`, using the embedding model it was built with."""
    with connect() as conn:
        stored = read(conn, collection)
    spec = spec_for_model_id(stored.embedding_model)
    retriever = compose_retriever(
        search,
        connect=connect,
        collection=collection,
        embedding_model=stored.embedding_model,
        embeddings=make_embeddings(spec, settings),
        sources=sources,
        k=k,
        make_reranker=lambda kind: build_reranker(kind, settings),
    )
    return retriever, stored, spec


def rag_config(
    stored: StoredCollection,
    spec: EmbeddingSpec,
    hts: HtsTable,
    sources: Sources,
    search: SearchSpec,
    model: ModelSpec = MODELS[DEFAULT_MODEL],
) -> dict[str, str]:
    """What identifies a vector RAG run (public: it goes into run.json; never a key).

    With the default model the keys and values are those of every run before stage 10;
    another model adds `provider` and `price_note`.
    """
    price = model.price
    # built_at too: a rebuild with the same inputs still makes new vectors, so resuming a run
    # across a rebuild is refused.
    config = {
        "model": model.model_id,
        "effort": model.effort,
        "max_tokens": str(model.max_tokens),
        "structured_output": model.structured_output,
        "prompt_sha256": rag_prompt_sha256(),
        "hts_sha256": hts.sha256,
        "price_input_per_mtok": str(price.input_per_mtok),
        "price_output_per_mtok": str(price.output_per_mtok),
        "collection": stored.name,
        "collection_inputs_sha256": stored.inputs_sha256,
        "collection_built_at": stored.built_at.isoformat(),
        "embedding_model": spec.model_id,
        "query_price_per_mtok": str(spec.price_per_mtok),
        "k": str(K_PROMPT),
        "sources": sources,
        "timeout_s": str(model.timeout_s),
        "max_retries": str(model.max_retries),
        "embedding_timeout_s": str(VOYAGE_TIMEOUT_S) if spec.provider == "voyage" else "default",
        **search_config(search),
    }
    if model.model_id != DEFAULT_MODEL:
        config["provider"] = model.provider
        config["price_note"] = model.price_note or ""
    return config


def _nothing() -> None:
    return None


@dataclass(frozen=True)
class AssembledClassifier:
    classifier: VectorRagClassifier
    retriever: BaseRetriever  # the classifier's search, also served alone by the MCP server
    config: dict[str, str]
    stored: StoredCollection
    hts: HtsTable
    tracing: Tracing | None
    close: Callable[[], None]  # flushes pending traces; never raises


def make_classifier(
    settings: ProviderSettings,
    retriever: BaseRetriever,
    stored: StoredCollection,
    spec: EmbeddingSpec,
    hts: HtsTable,
    *,
    sources: Sources,
    search: SearchSpec,
    session_id: str,
    tags: Sequence[str],
    build_model: BuildModel = build_structured_model,
    model: ModelSpec = MODELS[DEFAULT_MODEL],
    build_other: BuildOther = build_nvidia_model,
) -> AssembledClassifier:
    """The classifier over an open retriever (the evaluation opens its own, to map errors)."""
    if model.provider == "anthropic":
        if settings.anthropic_api_key is None:
            raise ConfigurationError("ANTHROPIC_API_KEY is not set: add it to .env")
        structured = build_model(settings.anthropic_api_key, RagAnswer)
    else:
        structured = build_other(model, settings, RagAnswer)
    tracing = langfuse_tracing(settings, session_id=session_id, tags=tags)
    classifier = VectorRagClassifier(
        retriever,
        structured,
        valid_codes=hts.codes,
        price=model.price,
        query_price_per_mtok=spec.price_per_mtok,
        rerank_price_per_mtok=RERANK_PRICES[search.rerank] if search.rerank != "none" else 0.0,
        invoke_config=tracing.config if tracing else None,
    )
    return AssembledClassifier(
        classifier=classifier,
        retriever=retriever,
        config=rag_config(stored, spec, hts, sources, search, model),
        stored=stored,
        hts=hts,
        tracing=tracing,
        close=tracing.close if tracing else _nothing,
    )


def build_rag_classifier(
    settings: ProviderSettings,
    *,
    connect: Connect,
    data_dir: Path,
    collection: str,
    sources: Sources = "all",
    search: SearchSpec = DEFAULT_SEARCH,
    session_id: str,
    tags: Sequence[str],
    build_model: BuildModel = build_structured_model,
    make_embeddings: MakeEmbeddings = build_embeddings,
) -> AssembledClassifier:
    """The vector RAG classifier over `collection`, with the HTS files in `data_dir`."""
    if settings.anthropic_api_key is None:
        raise ConfigurationError("ANTHROPIC_API_KEY is not set: add it to .env")
    hts = load_hts(data_dir)
    retriever, stored, spec = open_retriever(
        settings, connect, collection, sources, K_PROMPT, search, make_embeddings=make_embeddings
    )
    return make_classifier(
        settings,
        retriever,
        stored,
        spec,
        hts,
        sources=sources,
        search=search,
        session_id=session_id,
        tags=tags,
        build_model=build_model,
    )


def agent_config(stored: StoredCollection, spec: EmbeddingSpec, hts: HtsTable) -> dict[str, str]:
    """What identifies an agent run: the chosen search, the agent prompt, tools and limits."""
    return {
        **rag_config(stored, spec, hts, "all", DEFAULT_SEARCH),
        "prompt_sha256": agent_prompt_sha256(),
        "tools_sha256": tools_sha256(),
        "max_model_calls": str(MAX_MODEL_CALLS),
        "max_tool_calls": str(MAX_TOOL_CALLS),
        "max_hts_lines": str(MAX_HTS_LINES),
        "get_ruling_requires_search": "true",
        "interface": "agent",
    }


@dataclass(frozen=True)
class AssembledAgent:
    classifier: AgentClassifier
    config: dict[str, str]
    tracing: Tracing | None
    close: Callable[[], None]  # flushes pending traces; never raises


def make_agent_classifier(
    settings: ProviderSettings,
    retriever: BaseRetriever,
    read_ruling: RulingReader,
    stored: StoredCollection,
    spec: EmbeddingSpec,
    hts: HtsTable,
    *,
    session_id: str,
    tags: Sequence[str],
    build_chat: BuildChat = build_chat_model,
) -> AssembledAgent:
    """The tool-using agent over an open retriever and ruling reader (stage 9)."""
    if settings.anthropic_api_key is None:
        raise ConfigurationError("ANTHROPIC_API_KEY is not set: add it to .env")
    tracing = langfuse_tracing(settings, session_id=session_id, tags=tags)
    classifier = AgentClassifier(
        build_chat(settings.anthropic_api_key),
        retriever=retriever,
        hts=hts,
        read_ruling=read_ruling,
        price=PRICES[MODEL],
        query_price_per_mtok=spec.price_per_mtok,
        invoke_config=tracing.config if tracing else None,
    )
    return AssembledAgent(
        classifier=classifier,
        config=agent_config(stored, spec, hts),
        tracing=tracing,
        close=tracing.close if tracing else _nothing,
    )
