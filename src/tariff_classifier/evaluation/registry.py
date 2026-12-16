"""The classifiers the run command knows, by name.

Each factory gets a FactoryContext (never the evaluation directory, so no classifier can read
the labels) and returns a Classifier: the classify function, the configuration recorded in
run.json, and a close hook the run calls at the end, even after Ctrl+C.
"""

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import psycopg
from langchain_core.retrievers import BaseRetriever
from pydantic import SecretStr, ValidationError

from tariff_classifier import assembly
from tariff_classifier.assembly import K_PROMPT as K_PROMPT
from tariff_classifier.config import Settings
from tariff_classifier.domain.models import Classification
from tariff_classifier.embeddings import EmbeddingSpec, build_embeddings
from tariff_classifier.errors import ConfigurationError
from tariff_classifier.evalset.pool import read_manifest
from tariff_classifier.evaluation.baselines import always_abstain, most_common_code
from tariff_classifier.evaluation.runner import Classify, RunError
from tariff_classifier.hts_table import load_hts
from tariff_classifier.rag.answer import RagAnswer
from tariff_classifier.rag.llm_only import (
    EFFORT,
    MAX_RETRIES,
    MAX_TOKENS,
    MODEL,
    STRUCTURED_OUTPUT,
    TIMEOUT_S,
    LlmOnlyClassifier,
    StructuredModel,
    build_structured_model,
)
from tariff_classifier.rag.pricing import PRICES
from tariff_classifier.rag.prompt import prompt_sha256
from tariff_classifier.rag.tracing import langfuse_tracing
from tariff_classifier.retrieval.errors import RetrievalError
from tariff_classifier.retrieval.search import (
    DEFAULT_SEARCH,
    SearchSpec,
)
from tariff_classifier.retrieval.vector import (
    Sources,
    StoredCollection,
    connect_readonly,
    read_collection,
)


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


def _valid_codes(data_dir: Path) -> tuple[frozenset[str], str]:
    """Chapter 85 codes in any local HTS file, and a short hash of those files.

    The union: evaluation rulings date from 2025 on and may use a code a later revision
    changed. The hash goes into run.json, so resuming after the files change is refused.
    """
    try:
        table = load_hts(data_dir)
    except ConfigurationError as error:
        raise RunError(str(error)) from None
    return table.codes, table.sha256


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
        return assembly.open_retriever(
            settings,
            lambda: connect_readonly(url),
            collection,
            sources,
            k,
            search,
            make_embeddings=build_embeddings,
            read=read_collection,
        )
    except (RetrievalError, ConfigurationError) as error:
        raise RunError(str(error)) from None
    except psycopg.Error as error:
        # Server messages can echo connection details: the class name only (rule 7).
        raise RunError(f"database error ({type(error).__name__})") from None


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
            "timeout_s": str(TIMEOUT_S),
            "max_retries": str(MAX_RETRIES),
            "prompt_sha256": prompt_sha256(),
            "hts_sha256": hts_sha,
            "price_input_per_mtok": str(price.input_per_mtok),
            "price_output_per_mtok": str(price.output_per_mtok),
        }
        return Classifier(classify, config, tracing.close if tracing else _nothing)

    return factory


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
        try:
            hts = load_hts(context.data_dir)
        except ConfigurationError as error:
            raise RunError(str(error)) from None
        search = context.search
        retriever, stored, spec = open_retriever(
            context.collection, context.sources, K_PROMPT, search
        )
        tags = ["rag-vector", context.set_name, context.collection]
        if not search.is_default:
            tags.append(search.variant)
        assembled = assembly.make_classifier(
            settings,
            retriever,
            stored,
            spec,
            hts,
            sources=context.sources,
            search=search,
            session_id=context.run_id,
            tags=tags,
            build_model=build_model,
        )
        if assembled.tracing is None:
            print("Langfuse keys not set: running without traces", file=sys.stderr)
        return Classifier(assembled.classifier, assembled.config, assembled.close)

    return factory


CLASSIFIERS: dict[str, Factory] = {
    "always-abstain": _always_abstain,
    "most-common": _most_common,
    "llm-only": make_llm_only(),
    "rag-vector": make_rag_vector(),
}
