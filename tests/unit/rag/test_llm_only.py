"""The LLM-only classifier against fake models: no test calls a provider (rule 6)."""

from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig, RunnableLambda

from tariff_classifier.rag.answer import LlmAnswer
from tariff_classifier.rag.llm_only import LlmOnlyClassifier
from tariff_classifier.rag.pricing import PRICES
from tariff_classifier.rag.prompt import build_messages

VALID = frozenset({"85176200", "8517620090"})
USAGE = {"input_tokens": 800, "output_tokens": 1200, "total_tokens": 2000}
COST = 0.00068  # 800 x $0.10 + 1200 x $0.50 per million


def _raw(stop_reason: str = "end_turn", usage: bool = True) -> AIMessage:
    return AIMessage(
        content="",
        usage_metadata=USAGE if usage else None,
        response_metadata={"stop_reason": stop_reason},
    )


def _fake(
    parsed: LlmAnswer | None,
    *,
    error: BaseException | None = None,
    raw: AIMessage | None = None,
) -> RunnableLambda[list[BaseMessage], dict[str, Any]]:
    result = {"raw": raw or _raw(), "parsed": parsed, "parsing_error": error}
    return RunnableLambda(lambda messages: result)


def _classifier(model: Any, config: RunnableConfig | None = None) -> LlmOnlyClassifier:
    return LlmOnlyClassifier(
        model, valid_codes=VALID, price=PRICES["claude-haiku-5-5"], invoke_config=config
    )


def _answer(code: str | None) -> LlmAnswer:
    return LlmAnswer(code=code, rationale="Because.")


def test_valid_code_is_returned_with_its_cost() -> None:
    result = _classifier(_fake(_answer("8517.62.0090")))("a router")
    assert str(result.code) == "8517.62.0090" and result.abstain_reason is None
    assert result.cost_usd == pytest.approx(COST)


def test_null_code_abstains_out_of_scope_with_cost() -> None:
    result = _classifier(_fake(_answer(None)))("a pump")
    assert result.code is None and result.abstain_reason == "out_of_scope"
    assert result.cost_usd == pytest.approx(COST)


def test_chapter_84_code_abstains_out_of_scope() -> None:
    result = _classifier(_fake(_answer("8413.70.2004")))("a pump")
    assert result.code is None and result.abstain_reason == "out_of_scope"


def test_invented_code_abstains_invalid_with_cost() -> None:
    result = _classifier(_fake(_answer("8599.99.9999")))("a gadget")
    assert result.code is None and result.abstain_reason == "invalid_code"
    assert result.cost_usd == pytest.approx(COST)


def test_refusal_abstains_refused_with_cost() -> None:
    model = _fake(None, error=ValueError("refused"), raw=_raw("refusal"))
    result = _classifier(model)("something")
    assert result.code is None and result.abstain_reason == "refused"
    assert result.cost_usd == pytest.approx(COST)


@pytest.mark.parametrize("stop_reason", ["max_tokens", "end_turn"])
def test_parse_failure_abstains_unparsable_with_cost(stop_reason: str) -> None:
    model = _fake(None, error=ValueError("bad json"), raw=_raw(stop_reason))
    result = _classifier(model)("something")
    assert result.code is None and result.abstain_reason == "unparsable"
    assert result.cost_usd == pytest.approx(COST)


def test_missing_usage_gives_unknown_cost() -> None:
    result = _classifier(_fake(_answer("8517.62.0090"), raw=_raw(usage=False)))("a router")
    assert str(result.code) == "8517.62.0090" and result.cost_usd is None


def test_errors_before_billing_propagate() -> None:
    def fail(messages: list[BaseMessage]) -> dict[str, Any]:
        raise ConnectionError("network down")

    with pytest.raises(ConnectionError):
        _classifier(RunnableLambda(fail))("a router")


def test_model_receives_the_built_messages_and_the_invoke_config() -> None:
    seen: dict[str, Any] = {}

    def record(messages: list[BaseMessage], config: RunnableConfig) -> dict[str, Any]:
        seen["messages"], seen["metadata"] = messages, config.get("metadata")
        return {"raw": _raw(), "parsed": _answer("8517.62.0090"), "parsing_error": None}

    config: RunnableConfig = {"metadata": {"langfuse_session_id": "run-1"}}
    _classifier(RunnableLambda(record), config)("a router")
    assert seen["messages"] == build_messages("a router")
    assert seen["metadata"]["langfuse_session_id"] == "run-1"


def test_structured_model_builds_offline_and_hides_the_key() -> None:
    from pydantic import SecretStr

    from tariff_classifier.rag.llm_only import build_structured_model

    model = build_structured_model(SecretStr("sk-ant-LEAK-3"))
    assert "LEAK" not in repr(model) and "LEAK" not in str(model)


def test_answer_cut_at_max_tokens_is_unparsable_even_if_repaired() -> None:
    # LangChain repairs partial JSON, so a cut answer can still parse: it must not count.
    model = _fake(_answer("8517.62.0090"), raw=_raw("max_tokens"))
    result = _classifier(model)("a router")
    assert result.code is None and result.abstain_reason == "unparsable"
    assert result.cost_usd == pytest.approx(COST)


def test_real_structured_chain_repairs_a_cut_answer_and_reports_the_stop_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_anthropic import ChatAnthropic
    from langchain_core.outputs import ChatGeneration, ChatResult
    from pydantic import SecretStr

    from tariff_classifier.rag.llm_only import build_structured_model

    def generate(self: Any, messages: Any, *args: Any, **kwargs: Any) -> ChatResult:
        message = AIMessage(
            content='{"code": "8517.62.0090", "rationale": "A smartphone is a mach',
            usage_metadata=USAGE,
            response_metadata={"stop_reason": "max_tokens"},
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    monkeypatch.setattr(ChatAnthropic, "_generate", generate)
    result = _classifier(build_structured_model(SecretStr("sk-ant-test")))("a smartphone")
    assert result.code is None and result.abstain_reason == "unparsable"
    assert result.cost_usd == pytest.approx(COST)


def _find_chat(node: object, depth: int = 0) -> object | None:
    from langchain_anthropic import ChatAnthropic

    if isinstance(node, ChatAnthropic):
        return node
    if depth > 8:
        return None
    children: list[object] = []
    for name in ("first", "middle", "last", "steps", "bound", "steps__"):
        value = getattr(node, name, None)
        if isinstance(value, dict):
            children.extend(value.values())
        elif isinstance(value, list):
            children.extend(value)
        elif value is not None:
            children.append(value)
    for child in children:
        found = _find_chat(child, depth + 1)
        if found is not None:
            return found
    return None


def test_build_structured_model_sets_timeout_and_retries() -> None:
    from langchain_anthropic import ChatAnthropic
    from pydantic import SecretStr

    from tariff_classifier.rag.llm_only import build_structured_model

    chat = _find_chat(build_structured_model(SecretStr("sk-ant-x")))
    assert isinstance(chat, ChatAnthropic)
    assert chat.default_request_timeout == 30.0
    assert chat.max_retries == 2


@pytest.mark.parametrize("parsed", [_answer("8517.62.0090"), None])
def test_llm_only_records_tokens(parsed: LlmAnswer | None) -> None:
    c = _classifier(_fake(parsed))("A router")
    assert (c.input_tokens, c.output_tokens) == (800, 1200)
