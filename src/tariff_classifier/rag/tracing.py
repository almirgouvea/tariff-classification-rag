"""Optional Langfuse tracing for LLM calls made through LangChain.

Tracing is on only when both Langfuse keys are set. The client is built from Settings (the
.env file is read by pydantic-settings, not exported to the environment), and one trace per
call is grouped into a session named after the evaluation run. Tracing never changes an
answer: LangChain swallows callback errors, and close() never raises.
"""

import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from langchain_core.runnables import RunnableConfig
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler

from tariff_classifier.config import ProviderSettings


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
    )
    handler = CallbackHandler(public_key=public_key)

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
