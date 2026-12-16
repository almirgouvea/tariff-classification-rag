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
from fastapi.testclient import TestClient
from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from pydantic import SecretStr, ValidationError
from pydantic_settings import BaseSettings

from tariff_classifier import assembly
from tariff_classifier.api.app import create_app
from tariff_classifier.api.schemas import ClassifyResponse
from tariff_classifier.api.service import Service, load_service
from tariff_classifier.assembly import K_PROMPT as K_PROMPT
from tariff_classifier.config import ServiceSettings, Settings
from tariff_classifier.domain.models import Classification, HTSCode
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
    build_chat_model,
    build_structured_model,
)
from tariff_classifier.rag.models import DEFAULT_MODEL, MODELS, build_nvidia_model
from tariff_classifier.rag.pricing import PRICES
from tariff_classifier.rag.prompt import prompt_sha256
from tariff_classifier.rag.tracing import langfuse_tracing
from tariff_classifier.retrieval.errors import RetrievalError
from tariff_classifier.retrieval.search import (
    DEFAULT_SEARCH,
    SearchSpec,
)
from tariff_classifier.retrieval.vector import (
    RulingReader,
    Sources,
    StoredCollection,
    connect_readonly,
    read_collection,
    ruling_reader,
)


def _nothing() -> None:
    return None


@dataclass(frozen=True)
class FactoryContext:
    data_dir: Path
    index_exclusions: frozenset[str]
    run_id: str
    set_name: Literal["dev", "test"]
    collection: str | None = None  # rag-vector, rag-api and rag-agent
    sources: Sources = "all"
    search: SearchSpec = DEFAULT_SEARCH  # rag-vector only
    model: str = DEFAULT_MODEL  # rag-vector only: a key of rag.models.MODELS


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


def _load_settings[S: BaseSettings](load: Callable[[], S]) -> S:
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
    build_other: assembly.BuildOther = build_nvidia_model,
) -> Factory:
    """Vector RAG: the K_PROMPT nearest chunks of one collection as evidence for the model.

    The model is Haiku 5.5 unless the context names another catalog model (stage 10).
    """

    def factory(context: FactoryContext) -> Classifier:
        if context.collection is None:
            raise RunError("rag-vector needs --collection")
        model = MODELS.get(context.model)
        if model is None:
            raise RunError(f"unknown model {context.model}; known: {', '.join(MODELS)}")
        settings = _load_settings(load_settings)
        # Keys first: no database connection for a run that cannot call its model.
        if model.provider == "anthropic" and settings.anthropic_api_key is None:
            raise RunError("ANTHROPIC_API_KEY is not set: add it to .env")
        if model.provider == "nvidia" and settings.nvidia_api_key is None:
            raise RunError("NVIDIA_API_KEY is not set: add it to .env")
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
        if model.model_id != DEFAULT_MODEL:
            tags.append(model.model_id)
        try:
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
                model=model,
                build_other=build_other,
            )
        except ConfigurationError as error:
            raise RunError(str(error)) from None
        except Exception as error:
            # A provider client can fail while it is built; its message may echo the request.
            raise RunError(f"model setup failed ({type(error).__name__})") from None
        if assembled.tracing is None:
            print("Langfuse keys not set: running without traces", file=sys.stderr)
        return Classifier(assembled.classifier, assembled.config, assembled.close)

    return factory


def open_ruling_reader(
    collection: str, load_settings: Callable[[], Settings] = Settings
) -> RulingReader:
    """Reads one ruling's chunks from `collection` on a read-only connection per call."""
    settings = _load_settings(load_settings)
    url = settings.database_url
    return ruling_reader(lambda: connect_readonly(url), collection)


def make_rag_agent(
    load_settings: Callable[[], Settings] = Settings,
    build_chat: Callable[[SecretStr], BaseChatModel] = build_chat_model,
    open_retriever: OpenRetriever = open_retriever,
    open_ruling_reader: Callable[[str], RulingReader] = open_ruling_reader,
) -> Factory:
    """The tool-using agent (stage 9) over the chosen search: vector, all sources, k = 8."""

    def factory(context: FactoryContext) -> Classifier:
        if context.collection is None:
            raise RunError("rag-agent needs --collection")
        settings = _load_settings(load_settings)
        if settings.anthropic_api_key is None:
            raise RunError("ANTHROPIC_API_KEY is not set: add it to .env")
        try:
            hts = load_hts(context.data_dir)
        except ConfigurationError as error:
            raise RunError(str(error)) from None
        retriever, stored, spec = open_retriever(context.collection, "all", K_PROMPT)
        assembled = assembly.make_agent_classifier(
            settings,
            retriever,
            open_ruling_reader(context.collection),
            stored,
            spec,
            hts,
            session_id=context.run_id,
            tags=["rag-agent", context.set_name, context.collection],
            build_chat=build_chat,
        )
        if assembled.tracing is None:
            print("Langfuse keys not set: running without traces", file=sys.stderr)
        return Classifier(assembled.classifier, assembled.config, assembled.close)

    return factory


def _load_service(settings: ServiceSettings, data_dir: Path) -> Service:
    return load_service(settings, data_dir, rate_limit=False)


def make_rag_api(
    load_settings: Callable[[], ServiceSettings] = ServiceSettings,
    load: Callable[[ServiceSettings, Path], Service] = _load_service,
) -> Factory:
    """The served classifier, measured through its HTTP layer (in process, no rate limit).

    Each question is a real `POST /classify` through validation, serialization and error
    handling, against the service the API would run; only the TCP socket is skipped. A non-200
    answer raises, so the runner records the error class and `--resume` retries the case.
    """

    def factory(context: FactoryContext) -> Classifier:
        if context.collection is None:
            raise RunError("rag-api needs --collection")
        settings = _load_settings(load_settings)
        settings = settings.model_copy(update={"service_collection": context.collection})
        try:
            service = load(settings, context.data_dir)
        except ConfigurationError as error:
            raise RunError(str(error)) from None
        client = TestClient(create_app(lambda: service), raise_server_exceptions=False)
        client.__enter__()  # runs the lifespan; close() runs its shutdown

        def classify(description: str) -> Classification:
            response = client.post("/classify", json={"description": description})
            if response.status_code != 200:
                raise RuntimeError(f"api returned {response.status_code}")
            body = ClassifyResponse.model_validate(response.json())
            return Classification.model_validate(
                {
                    "code": HTSCode.parse(body.code) if body.code else None,
                    "abstain_reason": body.abstain_reason,
                    "cited_rulings": tuple(c.ruling for c in body.citations),
                    "cost_usd": body.cost_usd,
                }
            )

        def close() -> None:
            client.__exit__(None, None, None)

        return Classifier(classify, {**service.config, "interface": "http"}, close)

    return factory


CLASSIFIERS: dict[str, Factory] = {
    "always-abstain": _always_abstain,
    "most-common": _most_common,
    "llm-only": make_llm_only(),
    "rag-vector": make_rag_vector(),
    "rag-api": make_rag_api(),
    "rag-agent": make_rag_agent(),
}
