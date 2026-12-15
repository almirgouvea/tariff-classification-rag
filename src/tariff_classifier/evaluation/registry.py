"""The classifiers the run command knows, by name.

Each factory gets a FactoryContext (never the evaluation directory, so no classifier can read
the labels) and returns a Classifier: the classify function, the configuration recorded in
run.json, and a close hook the run calls at the end, even after Ctrl+C.
"""

import hashlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, Protocol

import psycopg
from langchain_core.retrievers import BaseRetriever
from pydantic import SecretStr, ValidationError

from tariff_classifier.config import Settings
from tariff_classifier.domain.models import Classification
from tariff_classifier.evalset.pool import read_manifest
from tariff_classifier.evaluation.baselines import always_abstain, most_common_code
from tariff_classifier.evaluation.runner import Classify, RunError, file_sha256
from tariff_classifier.ingestion.embedding import EmbeddingSpec, build_embeddings, spec_for_model_id
from tariff_classifier.ingestion.errors import IngestError
from tariff_classifier.rag.answer import RagAnswer
from tariff_classifier.rag.llm_only import (
    EFFORT,
    MAX_TOKENS,
    MODEL,
    STRUCTURED_OUTPUT,
    LlmOnlyClassifier,
    StructuredModel,
    build_structured_model,
)
from tariff_classifier.rag.pricing import PRICES
from tariff_classifier.rag.prompt import prompt_sha256, rag_prompt_sha256
from tariff_classifier.rag.tracing import langfuse_tracing
from tariff_classifier.rag.vector_rag import VectorRagClassifier
from tariff_classifier.retrieval.errors import RetrievalError
from tariff_classifier.retrieval.rerank import RERANK_PRICES, build_reranker
from tariff_classifier.retrieval.search import (
    DEFAULT_SEARCH,
    SearchSpec,
    compose_retriever,
    search_config,
)
from tariff_classifier.retrieval.vector import (
    Sources,
    StoredCollection,
    connect_readonly,
    read_collection,
)
from tariff_classifier.sources.hts import load_hts_codes


def _nothing() -> None:
    return None


@dataclass(frozen=True)
class FactoryContext:
    data_dir: Path
    index_exclusions: frozenset[str]
    run_id: str
    set_name: Literal["dev", "test"]
    collection: str | None = None  # rag-vector only
    sources: Sources = "all"
    search: SearchSpec = DEFAULT_SEARCH  # rag-vector only


@dataclass(frozen=True)
class Classifier:
    classify: Classify
    config: dict[str, str]
    close: Callable[[], None] = _nothing  # flushes pending traces; never raises


Factory = Callable[[FactoryContext], Classifier]


def _always_abstain(context: FactoryContext) -> Classifier:
    return Classifier(always_abstain, {})


def _most_common(context: FactoryContext) -> Classifier:
    manifest = read_manifest(context.data_dir / "manifest" / "rulings.csv")
    code = most_common_code(manifest, context.index_exclusions)

    def classify(description: str) -> Classification:
        return Classification(code=code, cost_usd=0.0)

    return Classifier(classify, {"code": str(code)})


def _hts_files(data_dir: Path) -> list[Path]:
    """The yearly basic editions and the current chapter 85 release (not the release list)."""
    hts = data_dir / "raw" / "hts"
    return sorted([*hts.glob("hts_*_basic.json"), *hts.glob("*_ch85.json")])


def _valid_codes(data_dir: Path) -> tuple[frozenset[str], str]:
    """Chapter 85 codes in any local HTS file, and a short hash of those files.

    The union: evaluation rulings date from 2025 on and may use a code a later revision
    changed. The hash goes into run.json, so resuming after the files change is refused.
    """
    files = _hts_files(data_dir)
    if not files:
        raise RunError(f"no HTS files in {data_dir / 'raw' / 'hts'}: run fetch-hts first")
    codes = frozenset().union(*(load_hts_codes(path) for path in files))
    listing = "".join(f"{path.name}:{file_sha256(path)}\n" for path in files)
    return codes, hashlib.sha256(listing.encode("utf-8")).hexdigest()[:12]


def _load_settings(load: Callable[[], Settings]) -> Settings:
    try:
        return load()
    except ValidationError as error:
        # Field names only (Settings hides inputs); `from None` keeps the original out of
        # the traceback anyway (rule 7).
        fields = ", ".join(str(e["loc"][0]).upper() for e in error.errors() if e["loc"])
        raise RunError(
            f"configuration is missing or invalid ({fields}): copy .env.example to .env "
            "and fill it in"
        ) from None


class OpenRetriever(Protocol):
    """A retriever over one collection, the collection as stored, and its embedding model."""

    def __call__(
        self, collection: str, sources: Sources, k: int, search: SearchSpec = ...
    ) -> tuple[BaseRetriever, StoredCollection, EmbeddingSpec]: ...


def open_retriever(
    collection: str,
    sources: Sources,
    k: int,
    search: SearchSpec = DEFAULT_SEARCH,
    load_settings: Callable[[], Settings] = Settings,
) -> tuple[BaseRetriever, StoredCollection, EmbeddingSpec]:
    """A read-only retriever over `collection`, using the embedding model it was built with."""
    settings = _load_settings(load_settings)
    url = settings.database_url
    try:
        with connect_readonly(url) as conn:
            stored = read_collection(conn, collection)
        spec = spec_for_model_id(stored.embedding_model)
        embeddings = build_embeddings(spec, settings)
        retriever = compose_retriever(
            search,
            connect=lambda: connect_readonly(url),
            collection=collection,
            embedding_model=stored.embedding_model,
            embeddings=embeddings,
            sources=sources,
            k=k,
            make_reranker=lambda kind: build_reranker(kind, settings),
        )
    except (RetrievalError, IngestError) as error:
        raise RunError(str(error)) from None
    except psycopg.Error as error:
        # Server messages can echo connection details: the class name only (rule 7).
        raise RunError(f"database error ({type(error).__name__})") from None
    return retriever, stored, spec


def make_llm_only(
    load_settings: Callable[[], Settings] = Settings,
    build_model: Callable[[SecretStr], StructuredModel] = build_structured_model,
) -> Factory:
    """The LLM-only baseline: Claude Haiku 5.5 with no retrieval, traced when Langfuse is set."""

    def factory(context: FactoryContext) -> Classifier:
        settings = _load_settings(load_settings)
        if settings.anthropic_api_key is None:
            raise RunError("ANTHROPIC_API_KEY is not set: add it to .env")
        valid_codes, hts_sha = _valid_codes(context.data_dir)
        price = PRICES[MODEL]
        tracing = langfuse_tracing(
            settings, session_id=context.run_id, tags=["llm-only", context.set_name]
        )
        if tracing is None:
            print("Langfuse keys not set: running without traces", file=sys.stderr)
        classify = LlmOnlyClassifier(
            build_model(settings.anthropic_api_key),
            valid_codes=valid_codes,
            price=price,
            invoke_config=tracing.config if tracing else None,
        )
        config = {
            "model": MODEL,
            "effort": EFFORT,
            "max_tokens": str(MAX_TOKENS),
            "structured_output": STRUCTURED_OUTPUT,
            "prompt_sha256": prompt_sha256(),
            "hts_sha256": hts_sha,
            "price_input_per_mtok": str(price.input_per_mtok),
            "price_output_per_mtok": str(price.output_per_mtok),
        }
        return Classifier(classify, config, tracing.close if tracing else _nothing)

    return factory


K_PROMPT: Final = 8  # chunks in the prompt (the selection metric is hit@8)


def make_rag_vector(
    load_settings: Callable[[], Settings] = Settings,
    build_model: Callable[[SecretStr, type[RagAnswer]], StructuredModel] = build_structured_model,
    open_retriever: OpenRetriever = open_retriever,
) -> Factory:
    """Vector RAG: the K_PROMPT nearest chunks of one collection as evidence for Haiku 5.5."""

    def factory(context: FactoryContext) -> Classifier:
        if context.collection is None:
            raise RunError("rag-vector needs --collection")
        settings = _load_settings(load_settings)
        if settings.anthropic_api_key is None:
            raise RunError("ANTHROPIC_API_KEY is not set: add it to .env")
        valid_codes, hts_sha = _valid_codes(context.data_dir)
        search = context.search
        retriever, stored, spec = open_retriever(
            context.collection, context.sources, K_PROMPT, search
        )
        price = PRICES[MODEL]
        tags = ["rag-vector", context.set_name, context.collection]
        if not search.is_default:
            tags.append(search.variant)
        tracing = langfuse_tracing(settings, session_id=context.run_id, tags=tags)
        if tracing is None:
            print("Langfuse keys not set: running without traces", file=sys.stderr)
        classify = VectorRagClassifier(
            retriever,
            build_model(settings.anthropic_api_key, RagAnswer),
            valid_codes=valid_codes,
            price=price,
            query_price_per_mtok=spec.price_per_mtok,
            rerank_price_per_mtok=RERANK_PRICES[search.rerank] if search.rerank != "none" else 0.0,
            invoke_config=tracing.config if tracing else None,
        )
        # built_at too: a rebuild with the same inputs still makes new vectors, so resuming
        # a run across a rebuild is refused.
        config = {
            "model": MODEL,
            "effort": EFFORT,
            "max_tokens": str(MAX_TOKENS),
            "structured_output": STRUCTURED_OUTPUT,
            "prompt_sha256": rag_prompt_sha256(),
            "hts_sha256": hts_sha,
            "price_input_per_mtok": str(price.input_per_mtok),
            "price_output_per_mtok": str(price.output_per_mtok),
            "collection": stored.name,
            "collection_inputs_sha256": stored.inputs_sha256,
            "collection_built_at": stored.built_at.isoformat(),
            "embedding_model": spec.model_id,
            "query_price_per_mtok": str(spec.price_per_mtok),
            "k": str(K_PROMPT),
            "sources": context.sources,
            **search_config(search),
        }
        return Classifier(classify, config, tracing.close if tracing else _nothing)

    return factory


CLASSIFIERS: dict[str, Factory] = {
    "always-abstain": _always_abstain,
    "most-common": _most_common,
    "llm-only": make_llm_only(),
    "rag-vector": make_rag_vector(),
}
