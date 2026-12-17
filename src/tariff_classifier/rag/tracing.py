"""Optional Langfuse tracing for LLM calls made through LangChain.

Tracing is on only when both Langfuse keys are set. The client is built from Settings (the
.env file is read by pydantic-settings, not exported to the environment), and one trace per
call is grouped into a session named after the evaluation run. Tracing never changes an
answer: LangChain swallows callback errors, and close() never raises.

Only the spans LangChain's callback records are exported. The Anthropic SDK also emits an
OpenTelemetry span for each call, which Langfuse would export by default: the call would show
twice in a trace and the trace's cost would double.
"""

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from langchain_core.runnables import RunnableConfig
from langfuse import Langfuse, is_langfuse_span
from langfuse.langchain import CallbackHandler

from tariff_classifier.config import ProviderSettings


class RedactedError(Exception):
    """Stands in for an error in a trace; its text is the original error's class name only."""


def _redacted(error: BaseException) -> RedactedError:
    return RedactedError(type(error).__name__)


class RedactingCallbackHandler(CallbackHandler):
    """Langfuse's handler, but a failed step is recorded with the error's class, not its text.

    Langfuse stores str(error) as the observation's status message. A provider or database
    error's text can hold a key or part of the database URL (rule 7), so the four error hooks
    pass on a stand-in that carries only the class name.
    """

    def on_retriever_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        return super().on_retriever_error(
            _redacted(error), run_id=run_id, parent_run_id=parent_run_id, **kwargs
        )

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().on_chain_error(
            _redacted(error), run_id=run_id, parent_run_id=parent_run_id, tags=tags, **kwargs
        )

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        return super().on_tool_error(
            _redacted(error), run_id=run_id, parent_run_id=parent_run_id, **kwargs
        )

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> Any:
        return super().on_llm_error(
            _redacted(error), run_id=run_id, parent_run_id=parent_run_id, **kwargs
        )


@dataclass(frozen=True)
class Tracing:
    config: RunnableConfig
    close: Callable[[], None]

    def for_session(self, session_id: str) -> RunnableConfig:
        """The same handler and tags, grouped under another session (one per API request)."""
        metadata = dict(self.config.get("metadata") or {})
        metadata["langfuse_session_id"] = session_id
        return {"callbacks": self.config.get("callbacks"), "metadata": metadata}


def langfuse_tracing(
    settings: ProviderSettings, *, session_id: str, tags: Sequence[str]
) -> Tracing | None:
    public_key, secret_key = settings.langfuse_public_key, settings.langfuse_secret_key
    if not public_key or secret_key is None:
        return None
    client = Langfuse(
        public_key=public_key,
        secret_key=secret_key.get_secret_value(),
        base_url=settings.langfuse_base_url,
        should_export_span=is_langfuse_span,
    )
    handler = RedactingCallbackHandler(public_key=public_key)

    def close() -> None:
        try:
            client.shutdown()
        except Exception as error:  # only the class name: the message could hold a key (rule 7)
            print(f"Langfuse flush failed ({type(error).__name__})", file=sys.stderr)

    config: RunnableConfig = {
        "callbacks": [handler],
        "metadata": {"langfuse_session_id": session_id, "langfuse_tags": list(tags)},
    }
    return Tracing(config=config, close=close)
