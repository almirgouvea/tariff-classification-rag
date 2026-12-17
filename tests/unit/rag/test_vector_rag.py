"""The vector RAG classifier against a fake retriever and fake models (rule 6)."""

from typing import Any, NamedTuple
from uuid import UUID

import pytest
from langchain_core.callbacks import BaseCallbackHandler, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig, RunnableLambda
from pydantic import Field

from tariff_classifier.rag.answer import RagAnswer
from tariff_classifier.rag.pricing import PRICES
from tariff_classifier.rag.vector_rag import VectorRagClassifier
from tariff_classifier.retrieval.errors import RetrievalError

VALID = frozenset({"8517620090", "85044095"})
USAGE = {"input_tokens": 800, "output_tokens": 1200, "total_tokens": 2000}
LLM_COST = 0.00068
DESCRIPTION = "A wireless router"  # 17 characters: 5 estimated tokens
QUERY_COST = 5 * 0.12 / 1_000_000


def doc(ref: str, source: str = "ruling", code: str = "8517.62.0090") -> Document:
    return Document(
        page_content=f"text {ref}", metadata={"ref": ref, "source": source, "codes": [code]}
    )


DOCS = [doc("N300001"), doc("8517.62.0090", "hts"), doc("N300002")]


class Fixed(BaseRetriever):
    documents: list[Document]
    tags_seen: list[list[str]] = Field(default_factory=list)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        self.tags_seen.append(list(run_manager.tags))
        return self.documents


def model(
    parsed: RagAnswer | None, stop: str = "end_turn", seen: list[Any] | None = None
) -> RunnableLambda[list[BaseMessage], dict[str, Any]]:
    raw = AIMessage(content="", usage_metadata=USAGE, response_metadata={"stop_reason": stop})

    def answer(messages: list[BaseMessage], config: RunnableConfig) -> dict[str, Any]:
        if seen is not None:
            seen.append((messages, config.get("tags")))
        return {"raw": raw, "parsed": parsed, "parsing_error": None}

    return RunnableLambda(answer)


def answer(code: str | None, *cited: str) -> RagAnswer:
    return RagAnswer(code=code, rationale="Because.", cited_rulings=list(cited))


def classifier(
    llm: Any, documents: list[Document] = DOCS, config: RunnableConfig | None = None
) -> VectorRagClassifier:
    return VectorRagClassifier(
        Fixed(documents=documents),
        llm,
        valid_codes=VALID,
        price=PRICES["claude-haiku-5-5"],
        query_price_per_mtok=0.12,
        invoke_config=config,
    )


def test_valid_code_is_returned_with_retrieved_citations_and_cost() -> None:
    result = classifier(model(answer("8517.62.0090", "N300002", "N300001")))(DESCRIPTION)
    assert str(result.code) == "8517.62.0090" and result.abstain_reason is None
    assert result.cited_rulings == ("N300002", "N300001")
    assert result.cost_usd == pytest.approx(LLM_COST + QUERY_COST)


def test_citation_not_retrieved_is_dropped() -> None:
    result = classifier(model(answer("8517.62.0090", "N399999", "N300001")))(DESCRIPTION)
    assert result.cited_rulings == ("N300001",)


def test_hts_line_refs_are_never_citations() -> None:
    result = classifier(model(answer("8517.62.0090", "8517.62.0090")))(DESCRIPTION)
    assert result.cited_rulings == ()


def test_invented_code_is_an_abstention_with_cost_and_no_citations() -> None:
    result = classifier(model(answer("8517.99.9999", "N300001")))(DESCRIPTION)
    assert result.code is None and result.abstain_reason == "invalid_code"
    assert result.cited_rulings == ()
    assert result.cost_usd == pytest.approx(LLM_COST + QUERY_COST)


@pytest.mark.parametrize(("stop", "reason"), [("refusal", "refused"), ("max_tokens", "unparsable")])
def test_refusal_and_cut_answers_are_abstentions(stop: str, reason: str) -> None:
    result = classifier(model(answer("8517.62.0090", "N300001"), stop))(DESCRIPTION)
    assert result.code is None and result.abstain_reason == reason


def test_empty_retrieval_still_answers() -> None:
    seen: list[Any] = []
    result = classifier(model(answer("8517.62.0090"), seen=seen), documents=[])(DESCRIPTION)
    assert str(result.code) == "8517.62.0090"
    messages, _ = seen[0]
    assert "<retrieved_context>\n</retrieved_context>" in messages[1].content


def test_retriever_and_model_get_the_tracing_config() -> None:
    seen: list[Any] = []
    retriever = Fixed(documents=DOCS)
    rag = VectorRagClassifier(
        retriever,
        model(answer("8517.62.0090"), seen=seen),
        valid_codes=VALID,
        price=PRICES["claude-haiku-5-5"],
        query_price_per_mtok=0.0,
        invoke_config={"tags": ["trace-me"]},
    )
    rag(DESCRIPTION)
    assert "trace-me" in retriever.tags_seen[0]
    assert "trace-me" in seen[0][1]


def test_rerank_cost_is_added() -> None:
    reranked = [
        Document(page_content=d.page_content, metadata={**d.metadata, "rerank_tokens": 1_000_000})
        for d in DOCS
    ]
    llm = model(answer("8517.62.0090"))
    plain = classifier(llm, documents=reranked)(DESCRIPTION)
    with_price = VectorRagClassifier(
        Fixed(documents=reranked),
        llm,
        valid_codes=VALID,
        price=PRICES["claude-haiku-5-5"],
        query_price_per_mtok=0.12,
        rerank_price_per_mtok=0.05,
    )(DESCRIPTION)
    assert plain.cost_usd is not None and with_price.cost_usd is not None
    assert with_price.cost_usd - plain.cost_usd == pytest.approx(0.05)


class Recording(BaseRetriever):
    documents: list[Document]
    configs: list[Any] = Field(default_factory=list)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        self.configs.append(run_manager.metadata)
        return self.documents


def test_answer_returns_documents_and_classification() -> None:
    result = classifier(model(answer("8517.62.0090", "N300002"))).answer(DESCRIPTION)
    assert str(result.classification.code) == "8517.62.0090"
    assert result.classification.cited_rulings == ("N300002",)
    assert [d.metadata["ref"] for d in result.documents] == ["N300001", "8517.62.0090", "N300002"]


def test_call_returns_the_classification_of_answer() -> None:
    c = classifier(model(answer("8517.62.0090", "N300001")))
    assert c(DESCRIPTION) == c.answer(DESCRIPTION).classification


def test_answer_uses_per_call_config() -> None:
    retriever = Recording(documents=DOCS)
    c = VectorRagClassifier(
        retriever,
        model(answer("8517.62.0090")),
        valid_codes=VALID,
        price=PRICES["claude-haiku-5-5"],
        query_price_per_mtok=0.12,
        invoke_config={"metadata": {"who": "constructor"}},
    )
    c.answer(DESCRIPTION, config={"metadata": {"who": "request"}})
    c.answer(DESCRIPTION)
    assert [m.get("who") for m in retriever.configs] == ["request", "constructor"]


@pytest.mark.parametrize("parsed", [answer("8517.62.0090", "N300001"), None])
def test_vector_rag_records_tokens(parsed: RagAnswer | None) -> None:
    c = VectorRagClassifier(
        Fixed(documents=DOCS),
        model(parsed),
        valid_codes=VALID,
        price=PRICES["claude-haiku-5-5"],
        query_price_per_mtok=0.12,
    )(DESCRIPTION)
    assert (c.input_tokens, c.output_tokens) == (800, 1200)


class Run(NamedTuple):
    kind: str
    name: str | None
    run_id: UUID
    parent: UUID | None


class RunTree(BaseCallbackHandler):
    """Records every run's parent, the way Langfuse builds a trace from them."""

    def __init__(self) -> None:
        self.runs: list[Run] = []

    def on_chain_start(
        self,
        serialized: Any,
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self.runs.append(Run("chain", kwargs.get("name"), run_id, parent_run_id))

    def on_retriever_start(
        self,
        serialized: Any,
        query: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        self.runs.append(Run("retriever", kwargs.get("name"), run_id, parent_run_id))


def test_one_question_is_one_trace_with_the_search_and_the_model_inside() -> None:
    # Langfuse makes one trace per root run: a search and a model call with no common parent
    # became two traces, and the search's trace had no session.
    tree = RunTree()
    classifier(model(answer("8517.62.0090")), config={"callbacks": [tree]})(DESCRIPTION)
    roots = [r for r in tree.runs if r.parent is None]
    assert [(r.kind, r.name) for r in roots] == [("chain", "classify_product")]
    children = sorted(r.kind for r in tree.runs if r.parent == roots[0].run_id)
    assert children == ["chain", "retriever"]


class Failing(BaseRetriever):
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        raise RetrievalError("the search is unavailable")


def test_a_search_error_still_raises_unchanged() -> None:
    # The evaluation records the class and the API maps it to 503: the parent run must not wrap it.
    rag = VectorRagClassifier(
        Failing(),
        model(answer("8517.62.0090")),
        valid_codes=VALID,
        price=PRICES["claude-haiku-5-5"],
        query_price_per_mtok=0.12,
    )
    with pytest.raises(RetrievalError, match="the search is unavailable"):
        rag(DESCRIPTION)
