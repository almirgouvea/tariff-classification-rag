"""An offline chat model for the agent tests: it replays scripted AIMessages, in order."""

from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

USAGE: dict[str, int] = {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100}


def call(name: str, call_id: str, **args: str) -> AIMessage:
    """A model turn asking for one tool call."""
    return AIMessage(
        "",
        tool_calls=[{"name": name, "args": args, "id": call_id}],
        usage_metadata=USAGE,
        response_metadata={"stop_reason": "tool_use"},
    )


def final(text: str, stop_reason: str = "end_turn") -> AIMessage:
    """A model turn with text only: the structured answer as JSON, or anything else."""
    return AIMessage(text, usage_metadata=USAGE, response_metadata={"stop_reason": stop_reason})


class ScriptedChat(BaseChatModel):
    """Replies with `replies` in order; `bind_tools` returns itself (create_agent binds tools)."""

    replies: list[AIMessage]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChat":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        reply = self.replies[self.calls]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=reply)])
