"""Classify a product with retrieved evidence: the vector RAG classifier (stage 6).

The description is searched, the passages found go to the same model as the LLM-only
baseline inside a data block, and the answer comes back with the rulings it cites. The code
must exist in the HTS, and only rulings this very search returned can be cited: a citation
the model invents is dropped. (The model's raw answer, with every citation, stays in the
Langfuse trace when tracing is on.) An abstention carries no citations.

This module depends on LangChain's BaseRetriever, never on a database: the caller decides
where the passages come from. Billing follows the LLM-only rules: once the provider has
answered, nothing raises; the cost adds the query embedding at its list price.
"""

from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig

from tariff_classifier.domain.models import Classification, HTSCode
from tariff_classifier.ingestion.chunking import estimate_tokens
from tariff_classifier.rag.answer import RagAnswer, read_answer, valid_citations
from tariff_classifier.rag.llm_only import StructuredModel
from tariff_classifier.rag.pricing import Price
from tariff_classifier.rag.prompt import build_rag_messages


class VectorRagClassifier:
    def __init__(
        self,
        retriever: BaseRetriever,
        model: StructuredModel,
        *,
        valid_codes: frozenset[str],
        price: Price,
        query_price_per_mtok: float,
        invoke_config: RunnableConfig | None = None,
    ) -> None:
        self._retriever = retriever
        self._model = model
        self._valid_codes = valid_codes
        self._price = price
        self._query_price_per_mtok = query_price_per_mtok
        self._invoke_config = invoke_config

    def __call__(self, description: str) -> Classification:
        documents = self._retriever.invoke(description, config=self._invoke_config)
        messages = build_rag_messages(description, documents)
        result = self._model.invoke(messages, config=self._invoke_config)
        outcome, parsed, llm_cost = read_answer(result, RagAnswer, self._valid_codes, self._price)
        query_cost = estimate_tokens(description) * self._query_price_per_mtok / 1_000_000
        cost = llm_cost + query_cost if llm_cost is not None else None
        if not isinstance(outcome, HTSCode):
            return Classification(code=None, abstain_reason=outcome, cost_usd=cost)
        retrieved = [
            d.metadata.get("ref", "") for d in documents if d.metadata.get("source") == "ruling"
        ]
        cited = valid_citations(parsed.cited_rulings if parsed else [], retrieved)
        return Classification(code=outcome, cited_rulings=cited, cost_usd=cost)
