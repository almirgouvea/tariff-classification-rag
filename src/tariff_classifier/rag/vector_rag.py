"""Classify a product with retrieved evidence: the vector RAG classifier (stage 6).

The description is searched, the passages found go to the same model as the LLM-only
baseline inside a data block, and the answer comes back with the rulings it cites. The code
must exist in the HTS, and only rulings this very search returned can be cited: a citation
the model invents is dropped. (The model's raw answer, with every citation, stays in the
Langfuse trace when tracing is on.) An abstention carries no citations.

This module depends on LangChain's BaseRetriever, never on a database: the caller decides
where the passages come from. Billing follows the LLM-only rules: once the provider has
answered, nothing raises; the cost adds the query embedding and, when a reranker ran, the
tokens it processed, at their list prices.

Each answer runs as one LangChain run named `classify_product`, with the search and the model
call inside it, so a tracer such as Langfuse shows one question as one trace.
"""

from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig, RunnableLambda

from tariff_classifier.domain.models import Classification, HTSCode
from tariff_classifier.rag.answer import RagAnswer, read_answer, usage_tokens, valid_citations
from tariff_classifier.rag.llm_only import StructuredModel
from tariff_classifier.rag.pricing import Price
from tariff_classifier.rag.prompt import build_rag_messages
from tariff_classifier.tokens import estimate_tokens


@dataclass(frozen=True)
class RagResult:
    """The answer and the passages it was given (the service shows the cited ones)."""

    classification: Classification
    documents: tuple[Document, ...]


class VectorRagClassifier:
    def __init__(
        self,
        retriever: BaseRetriever,
        model: StructuredModel,
        *,
        valid_codes: frozenset[str],
        price: Price,
        query_price_per_mtok: float,
        rerank_price_per_mtok: float = 0.0,
        invoke_config: RunnableConfig | None = None,
    ) -> None:
        self._retriever = retriever
        self._model = model
        self._valid_codes = valid_codes
        self._price = price
        self._query_price_per_mtok = query_price_per_mtok
        self._rerank_price_per_mtok = rerank_price_per_mtok
        self._invoke_config = invoke_config
        # The parent run of one answer; it passes its own config on, so both steps nest in it.
        self._run = RunnableLambda(self._answer, name="classify_product")

    def __call__(self, description: str) -> Classification:
        return self.answer(description).classification

    def answer(self, description: str, config: RunnableConfig | None = None) -> RagResult:
        """Classify with the retrieved passages; `config` replaces the constructor's (tracing)."""
        return self._run.invoke(description, config if config is not None else self._invoke_config)

    def _answer(self, description: str, config: RunnableConfig) -> RagResult:
        documents = self._retriever.invoke(description, config=config)
        messages = build_rag_messages(description, documents)
        result = self._model.invoke(messages, config=config)
        outcome, parsed, llm_cost = read_answer(result, RagAnswer, self._valid_codes, self._price)
        query_cost = estimate_tokens(description) * self._query_price_per_mtok / 1_000_000
        # A reranker tags each chunk with the tokens it processed for this question.
        rerank_tokens = int(documents[0].metadata.get("rerank_tokens", 0)) if documents else 0
        query_cost += rerank_tokens * self._rerank_price_per_mtok / 1_000_000
        cost = llm_cost + query_cost if llm_cost is not None else None
        evidence = tuple(documents)
        tokens_in, tokens_out = usage_tokens(result)
        tokens = {"input_tokens": tokens_in, "output_tokens": tokens_out}
        if not isinstance(outcome, HTSCode):
            abstained = Classification(code=None, abstain_reason=outcome, cost_usd=cost, **tokens)
            return RagResult(abstained, evidence)
        retrieved = [
            d.metadata.get("ref", "") for d in documents if d.metadata.get("source") == "ruling"
        ]
        cited = valid_citations(parsed.cited_rulings if parsed else [], retrieved)
        answered = Classification(code=outcome, cited_rulings=cited, cost_usd=cost, **tokens)
        return RagResult(answered, evidence)
