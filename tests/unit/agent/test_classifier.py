"""The agent classifier (stage 9) with a scripted model: no provider is ever called."""

import json
from collections.abc import Callable

import pytest
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.retrievers import BaseRetriever
from pydantic import SecretStr

from tariff_classifier.agent.classifier import MAX_MODEL_CALLS, AgentClassifier
from tariff_classifier.agent.tools import MAX_TOOL_CALLS
from tariff_classifier.domain.models import HTSCode
from tariff_classifier.hts_table import HtsEntry, HtsTable
from tariff_classifier.rag.llm_only import build_chat_model
from tariff_classifier.rag.pricing import Price, cost_usd
from tariff_classifier.retrieval.errors import RetrievalError

from .fakes import USAGE, ScriptedChat, call, final

PRICE = Price(input_per_mtok=0.1, output_per_mtok=0.5)
QUERY_PRICE = 0.12
CODE = "8516500060"


def answer(code: str | None, cited: list[str] | None = None) -> str:
    return json.dumps({"code": code, "rationale": "r", "cited_rulings": cited or []})


class Fixed(BaseRetriever):
    docs: list[Document]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return self.docs


class Broken(BaseRetriever):
    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        raise RetrievalError("database unreachable")


def hts() -> HtsTable:
    entries = {
        CODE: HtsEntry(code=HTSCode(digits=CODE), description="Heaters", general_rate="Free")
    }
    return HtsTable(codes=frozenset(entries), sha256="x", entries=entries)


DOCS = [
    Document(page_content="a heater ruling", metadata={"ref": "N111111", "source": "ruling"}),
    Document(page_content="heater line", metadata={"ref": "8516.50.0060", "source": "hts"}),
]


def read_text(ref: str) -> list[Document]:
    return [Document(page_content=f"text {ref}", metadata={"ref": ref})]


def classifier(
    chat: ScriptedChat,
    retriever: BaseRetriever | None = None,
    read_ruling: Callable[[str], list[Document]] = read_text,
) -> AgentClassifier:
    return AgentClassifier(
        chat,
        retriever=retriever or Fixed(docs=DOCS),
        hts=hts(),
        read_ruling=read_ruling,
        price=PRICE,
        query_price_per_mtok=QUERY_PRICE,
    )


def calls_cost(n: int) -> float:
    one = cost_usd(PRICE, 1000, 100)
    assert one is not None
    return n * one


def test_answers_with_a_cited_retrieved_ruling() -> None:
    chat = ScriptedChat(
        replies=[
            call("search", "c1", query="water heater"),
            call("hts_lookup", "c2", code="8516.50"),
            final(answer("8516.50.0060", ["N111111", "N999999"])),
        ]
    )
    result = classifier(chat).answer("A storage water heater")
    c = result.classification
    assert c.code == HTSCode(digits=CODE)
    assert c.cited_rulings == ("N111111",)
    assert c.steps == ("model", "search", "model", "hts_lookup:851650", "model")
    assert c.cost_usd is not None and c.cost_usd > calls_cost(3)
    assert c.cost_usd == pytest.approx(calls_cost(3), abs=1e-6)
    assert {d.metadata["ref"] for d in result.documents} == {"N111111", "8516.50.0060"}


def test_unparsable_final_answer_abstains_with_cost() -> None:
    chat = ScriptedChat(replies=[call("search", "c1", query="q"), final("not json", "max_tokens")])
    c = classifier(chat)("A heater")
    assert c.code is None and c.abstain_reason == "unparsable"
    assert c.cost_usd is not None and c.cost_usd >= calls_cost(2)


def test_refusal_abstains_with_cost() -> None:
    chat = ScriptedChat(replies=[final("", "refusal")])
    c = classifier(chat)("A heater")
    assert c.abstain_reason == "refused" and c.cited_rulings == ()
    assert c.cost_usd == pytest.approx(calls_cost(1))


def test_model_call_limit_gives_step_limit() -> None:
    replies = [call("search", f"c{i}", query=f"q{i}") for i in range(MAX_MODEL_CALLS + 2)]
    chat = ScriptedChat(replies=replies)
    c = classifier(chat)("A heater")
    assert c.abstain_reason == "step_limit"
    assert c.steps.count("model") == MAX_MODEL_CALLS == chat.calls
    assert c.cost_usd is not None and c.cost_usd >= calls_cost(MAX_MODEL_CALLS)


def test_invented_code_is_invalid_code() -> None:
    chat = ScriptedChat(replies=[final(answer("8599.99.9999"))])
    assert classifier(chat)("A heater").abstain_reason == "invalid_code"


def test_tool_infrastructure_error_raises() -> None:
    chat = ScriptedChat(replies=[call("search", "c1", query="q"), final(answer(None))])
    with pytest.raises(RetrievalError):
        classifier(chat, retriever=Broken())("A heater")


def test_state_does_not_leak_between_questions() -> None:
    chat = ScriptedChat(
        replies=[
            call("search", "c1", query="q"),
            final(answer("8516.50.0060", ["N111111"])),
            call("get_ruling", "c2", number="N111111"),
            final(answer("8516.50.0060", ["N111111"])),
        ]
    )
    agent = classifier(chat, retriever=Fixed(docs=DOCS))
    first = agent("A heater")
    second = agent("Another heater")
    assert first.cited_rulings == ("N111111",)
    assert second.steps == ("model", "get_ruling_refused:N111111", "model")
    assert second.cited_rulings == ()


def test_build_chat_model_sets_timeouts() -> None:
    chat = build_chat_model(SecretStr("sk-test"))
    assert chat.default_request_timeout == 30.0 and chat.max_retries == 2
    assert chat.model == "claude-haiku-5-5"


def test_parallel_get_ruling_with_its_search_is_refused_in_order() -> None:
    both = AIMessage(
        "",
        tool_calls=[
            {"name": "search", "args": {"query": "water heater"}, "id": "c1"},
            {"name": "get_ruling", "args": {"number": "N111111"}, "id": "c2"},
        ],
        usage_metadata=USAGE,
        response_metadata={"stop_reason": "tool_use"},
    )
    chat = ScriptedChat(replies=[both, final(answer("8516.50.0060", ["N111111"]))])
    c = classifier(chat).answer("A storage water heater").classification
    assert c.steps == ("model", "search", "get_ruling_refused:N111111", "model")
    assert c.cited_rulings == ("N111111",)  # the search did return it


def test_max_tokens_on_the_last_allowed_call_is_step_limit() -> None:
    replies = [call("search", f"c{i}", query=f"q{i}") for i in range(MAX_MODEL_CALLS)]
    cut = replies[-1].model_copy(update={"response_metadata": {"stop_reason": "max_tokens"}})
    chat = ScriptedChat(replies=[*replies[:-1], cut])
    c = classifier(chat)("A heater")
    assert c.abstain_reason == "step_limit"
    assert c.cost_usd == pytest.approx(calls_cost(MAX_MODEL_CALLS), abs=1e-6)


def test_refusal_in_a_later_turn_abstains_with_cost() -> None:
    chat = ScriptedChat(replies=[call("search", "c1", query="q"), final("", "refusal")])
    c = classifier(chat)("A heater")
    assert c.abstain_reason == "refused" and c.steps == ("model", "search", "model")
    assert c.cost_usd == pytest.approx(calls_cost(2), abs=1e-6)


def test_ruling_reader_error_raises() -> None:
    def broken(ref: str) -> list[Document]:
        raise RetrievalError("database unavailable")

    chat = ScriptedChat(
        replies=[
            call("search", "c1", query="q"),
            call("get_ruling", "c2", number="N111111"),
            final(answer(None)),
        ]
    )
    with pytest.raises(RetrievalError):
        classifier(chat, read_ruling=broken)("A heater")


def test_parallel_calls_past_the_tool_budget_still_answer() -> None:
    n = MAX_TOOL_CALLS + 2
    many = AIMessage(
        "",
        tool_calls=[
            {"name": "hts_lookup", "args": {"code": "8516.50"}, "id": f"c{i}"} for i in range(n)
        ],
        usage_metadata=USAGE,
        response_metadata={"stop_reason": "tool_use"},
    )
    chat = ScriptedChat(replies=[many, final(answer("8516.50.0060"))])
    c = classifier(chat)("A heater")
    assert c.code == HTSCode(digits=CODE)
    assert c.steps[0] == "model" and c.steps[-1] == "model"
    assert c.steps.count("hts_lookup:851650") == MAX_TOOL_CALLS
    assert c.steps.count("over_budget:hts_lookup") == 2


def test_agent_records_summed_tokens() -> None:
    chat = ScriptedChat(
        replies=[
            call("search", "c1", query="q"),
            call("hts_lookup", "c2", code="8516.50"),
            final(answer("8516.50.0060")),
        ]
    )
    c = classifier(chat)("A heater")
    assert (c.input_tokens, c.output_tokens) == (3000, 300)


def test_agent_openai_format_refusal_abstains() -> None:
    refusal = AIMessage(
        "", usage_metadata=USAGE, response_metadata={"finish_reason": "stop", "refusal": "no"}
    )
    c = classifier(ScriptedChat(replies=[refusal]))("A heater")
    assert c.abstain_reason == "refused"
    assert c.cost_usd == pytest.approx(calls_cost(1))
