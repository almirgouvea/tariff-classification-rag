"""Langfuse tracing with fake clients: no test reaches Langfuse (rule 6)."""

import traceback
from typing import Any, ClassVar
from uuid import UUID, uuid4

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import RunnableLambda
from langfuse._client.constants import LANGFUSE_TRACER_NAME
from langfuse.langchain import CallbackHandler
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.util.instrumentation import InstrumentationScope
from pydantic import SecretStr

from tariff_classifier.config import Settings
from tariff_classifier.rag import tracing
from tariff_classifier.rag.answer import LlmAnswer
from tariff_classifier.rag.llm_only import LlmOnlyClassifier
from tariff_classifier.rag.pricing import PRICES
from tariff_classifier.rag.tracing import RedactingCallbackHandler, langfuse_tracing

DB_URL = "postgresql://user:pass@localhost:5432/customs"


class FakeClient:
    instances: ClassVar[list["FakeClient"]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.shutdowns = 0
        self.fail = False
        FakeClient.instances.append(self)

    def shutdown(self) -> None:
        self.shutdowns += 1
        if self.fail:
            raise RuntimeError("could not reach Langfuse with sk-lf-LEAK-9")


class FakeHandler(BaseCallbackHandler):
    def __init__(self, *, public_key: str | None = None) -> None:
        self.public_key = public_key


@pytest.fixture(autouse=True)
def _fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeClient.instances = []
    monkeypatch.setattr(tracing, "Langfuse", FakeClient)
    monkeypatch.setattr(tracing, "RedactingCallbackHandler", FakeHandler)


def _settings(public: str | None = "pk-lf-1", secret: str | None = "sk-lf-LEAK-9") -> Settings:
    return Settings(
        _env_file=None,
        database_url=DB_URL,
        langfuse_public_key=public,
        langfuse_secret_key=SecretStr(secret) if secret else None,
    )


@pytest.mark.parametrize(("public", "secret"), [(None, None), ("pk-lf-1", None), (None, "sk")])
def test_no_tracing_without_both_keys(public: str | None, secret: str | None) -> None:
    assert langfuse_tracing(_settings(public, secret), session_id="r", tags=["x"]) is None
    assert FakeClient.instances == []


def test_tracing_config_carries_session_and_tags() -> None:
    run_id = "20261209-120000-llm-only-dev"
    t = langfuse_tracing(_settings(), session_id=run_id, tags=["llm-only", "dev"])
    assert t is not None
    assert t.config.get("metadata") == {
        "langfuse_session_id": run_id,
        "langfuse_tags": ["llm-only", "dev"],
    }
    callbacks = t.config.get("callbacks")
    assert isinstance(callbacks, list)
    [handler] = callbacks
    assert isinstance(handler, FakeHandler) and handler.public_key == "pk-lf-1"
    [client] = FakeClient.instances
    kwargs = dict(client.kwargs)
    kwargs.pop("should_export_span")
    assert kwargs == {
        "public_key": "pk-lf-1",
        "secret_key": "sk-lf-LEAK-9",
        "base_url": "https://cloud.langfuse.com",
    }


def _span(scope: str) -> ReadableSpan:
    return ReadableSpan(
        name="anthropic.messages.create",
        attributes={"gen_ai.provider.name": "anthropic"},
        instrumentation_scope=InstrumentationScope(scope),
    )


def test_only_langfuse_spans_are_exported() -> None:
    # The Anthropic SDK emits its own OpenTelemetry span for each call. Langfuse exports gen_ai
    # spans by default, so the call showed twice in a trace and the trace's cost doubled.
    langfuse_tracing(_settings(), session_id="r", tags=[])
    [client] = FakeClient.instances
    export = client.kwargs["should_export_span"]
    assert export(_span(LANGFUSE_TRACER_NAME)) is True
    assert export(_span("com.anthropic.sdk.python")) is False


def test_close_flushes_and_swallows_errors(capsys: pytest.CaptureFixture[str]) -> None:
    t = langfuse_tracing(_settings(), session_id="r", tags=[])
    assert t is not None
    [client] = FakeClient.instances
    t.close()
    assert client.shutdowns == 1
    client.fail = True
    t.close()
    captured = capsys.readouterr()
    assert "Langfuse flush failed (RuntimeError)" in captured.err
    assert "LEAK" not in captured.out + captured.err


class _Exploding(BaseCallbackHandler):
    def on_chain_start(self, serialized: Any, inputs: Any, *, run_id: UUID, **kwargs: Any) -> None:
        raise RuntimeError("tracing backend down")


def test_failing_callback_does_not_change_the_answer() -> None:
    raw = AIMessage(
        content="", usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
    )
    answer = LlmAnswer(code="8517.62.0090", rationale="Router.")

    def model(messages: list[BaseMessage]) -> dict[str, Any]:
        return {"raw": raw, "parsed": answer, "parsing_error": None}

    def classify(config: Any) -> Any:
        return LlmOnlyClassifier(
            RunnableLambda(model),
            valid_codes=frozenset({"8517620090"}),
            price=PRICES["claude-haiku-5-5"],
            invoke_config=config,
        )("a router")

    assert classify({"callbacks": [_Exploding()]}) == classify(None)


def test_settings_error_with_langfuse_secret_does_not_leak(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-LEAKCHECK-1")
    with pytest.raises(Exception) as excinfo:
        Settings(_env_file=None)
    assert "LEAKCHECK" not in "".join(traceback.format_exception(excinfo.value))
    monkeypatch.setenv("DATABASE_URL", DB_URL)
    assert "LEAKCHECK" not in repr(Settings(_env_file=None))


def test_for_session_keeps_handler_and_sets_session() -> None:
    t = langfuse_tracing(_settings(), session_id="api-startup", tags=["api", "c"])
    assert t is not None
    config = t.for_session("req-123")
    assert config.get("callbacks") == t.config.get("callbacks")
    assert config.get("metadata") == {
        "langfuse_session_id": "req-123",
        "langfuse_tags": ["api", "c"],
    }


ERROR_HOOKS = ("on_retriever_error", "on_chain_error", "on_tool_error", "on_llm_error")


@pytest.mark.parametrize("hook", ERROR_HOOKS)
def test_trace_errors_carry_only_the_class(hook: str, monkeypatch: pytest.MonkeyPatch) -> None:
    # Langfuse records str(error) as the observation's status; a provider or database message
    # can hold a key or the database URL, so the trace gets the class name only (rule 7).
    seen: list[BaseException] = []

    def record(self: Any, error: BaseException, **kwargs: Any) -> None:
        seen.append(error)

    monkeypatch.setattr(CallbackHandler, hook, record)
    handler = RedactingCallbackHandler(public_key="pk-lf-test")  # the real class, not the fake
    getattr(handler, hook)(
        ConnectionError("postgresql://u:SECRET@h sk-ant-SECRET"), run_id=uuid4(), tags=["x"]
    )
    [error] = seen
    assert str(error) == "ConnectionError" and "SECRET" not in repr(error)
    assert error.__cause__ is None and error.__context__ is None
