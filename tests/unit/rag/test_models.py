"""The model catalog and the NVIDIA adapter (stage 10): fake chats only, no network (rule 6)."""

import json
import traceback
from typing import Any, ClassVar

import pytest
import requests
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableLambda
from pydantic import SecretStr

from tariff_classifier.config import ProviderSettings
from tariff_classifier.errors import ConfigurationError
from tariff_classifier.rag import models
from tariff_classifier.rag.answer import RagAnswer, read_answer
from tariff_classifier.rag.llm_only import (
    EFFORT,
    MAX_RETRIES,
    MAX_TOKENS,
    MODEL,
    STRUCTURED_OUTPUT,
    TIMEOUT_S,
)
from tariff_classifier.rag.models import (
    DEFAULT_MODEL,
    MODELS,
    build_nvidia_model,
    nvidia_structured,
)
from tariff_classifier.rag.pricing import PRICES, Price

NVIDIA_IDS = ("nvidia/nemotron-3.5-lightning-30b-a3b", "qwen/qwen4-35b-a3b")
USAGE = {"input_tokens": 500, "output_tokens": 1500, "total_tokens": 2000}
ANSWER = '{"code": "8516.71.0000", "rationale": "r", "cited_rulings": []}'


def test_catalog_values() -> None:
    claude = MODELS[DEFAULT_MODEL]
    assert DEFAULT_MODEL == MODEL == "claude-haiku-5-5"
    assert (claude.provider, claude.effort, claude.max_tokens) == ("anthropic", EFFORT, MAX_TOKENS)
    assert (claude.timeout_s, claude.max_retries) == (TIMEOUT_S, MAX_RETRIES)
    assert claude.structured_output == STRUCTURED_OUTPUT and claude.price == PRICES[MODEL]
    assert claude.price_note is None
    assert set(MODELS) == {DEFAULT_MODEL, *NVIDIA_IDS}
    for model_id in NVIDIA_IDS:
        spec = MODELS[model_id]
        assert spec.model_id == model_id and spec.provider == "nvidia"
        assert (spec.max_tokens, spec.timeout_s, spec.max_retries) == (16384, 300.0, 0)
        assert spec.effort == "provider default"
        assert spec.structured_output == "response_format json_schema strict"
        assert spec.price == Price(input_per_mtok=0.0, output_per_mtok=0.0)
        assert spec.price_note == "NVIDIA trial, free"


def chat(content: Any, **metadata: Any) -> RunnableLambda[list[BaseMessage], AIMessage]:
    reply = AIMessage(
        content=content,
        usage_metadata=USAGE,
        response_metadata=metadata or {"finish_reason": "stop"},
    )
    return RunnableLambda(lambda messages: reply)


def test_nvidia_adapter_parses_json() -> None:
    result = nvidia_structured(chat(f"  {ANSWER}\n"), RagAnswer).invoke([])
    assert isinstance(result["parsed"], RagAnswer) and result["parsed"].code == "8516.71.0000"
    assert isinstance(result["raw"], AIMessage) and result["parsing_error"] is None


def test_nvidia_adapter_joins_text_blocks() -> None:
    blocks = [{"type": "text", "text": ANSWER[:10]}, {"type": "text", "text": ANSWER[10:]}]
    result = nvidia_structured(chat(blocks), RagAnswer).invoke([])
    assert isinstance(result["parsed"], RagAnswer)


@pytest.mark.parametrize("content", ["not json", "", '{"code": "8516.71.0000"}'])
def test_nvidia_adapter_unreadable_is_not_an_error(content: str) -> None:
    result = nvidia_structured(chat(content), RagAnswer).invoke([])
    assert result["parsed"] is None and result["parsing_error"] is not None
    outcome, _, cost = read_answer(result, RagAnswer, frozenset({"8516710000"}), Price(0.0, 0.0))
    assert outcome == "unparsable" and cost == 0.0


def test_nvidia_adapter_cut_answer_is_unparsable() -> None:
    result = nvidia_structured(chat(ANSWER, finish_reason="length"), RagAnswer).invoke([])
    outcome, _, _ = read_answer(result, RagAnswer, frozenset({"8516710000"}), Price(0.0, 0.0))
    assert outcome == "unparsable"


def test_nvidia_adapter_provider_error_raises() -> None:
    def gone(messages: list[BaseMessage]) -> AIMessage:
        raise requests.HTTPError("410 Gone")

    with pytest.raises(requests.HTTPError):
        nvidia_structured(RunnableLambda(gone), RagAnswer).invoke([])


def test_build_nvidia_model_needs_its_key() -> None:
    settings = ProviderSettings(_env_file=None, anthropic_api_key=SecretStr("sk-ant-LEAK"))
    with pytest.raises(ConfigurationError, match="NVIDIA_API_KEY") as excinfo:
        build_nvidia_model(MODELS["qwen/qwen4-35b-a3b"], settings, RagAnswer)
    assert "LEAK" not in "".join(traceback.format_exception(excinfo.value))


class Recorder:
    """Stands in for ChatNVIDIA: records its arguments and what it is bound to."""

    made: ClassVar[list["Recorder"]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.bound: dict[str, Any] = {}
        Recorder.made.append(self)

    def bind(self, **kwargs: Any) -> RunnableLambda[list[BaseMessage], AIMessage]:
        self.bound = kwargs
        return chat(ANSWER)


def test_build_nvidia_model_sets_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(models, "ChatNVIDIA", Recorder)
    settings = ProviderSettings(_env_file=None, nvidia_api_key=SecretStr("nvapi-LEAK"))
    structured = build_nvidia_model(MODELS["qwen/qwen4-35b-a3b"], settings, RagAnswer)
    made = Recorder.made[-1]
    assert made.kwargs["model"] == "qwen/qwen4-35b-a3b"
    assert made.kwargs["max_completion_tokens"] == 16384 and made.kwargs["timeout"] == 300.0
    assert made.kwargs["usage_telemetry_enabled"] is False
    response_format = made.bound["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"] == RagAnswer.model_json_schema()
    assert isinstance(structured.invoke([])["parsed"], RagAnswer)
    assert "LEAK" not in json.dumps(response_format)
