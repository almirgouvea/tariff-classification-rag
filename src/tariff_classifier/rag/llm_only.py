"""Classify a product with an LLM alone, no retrieval: the baseline the RAG stages must beat.

Once the provider has answered, the call is billed, so the classifier never raises after
that point: a refusal, an unreadable answer or an invented code becomes an abstention that
still carries the cost. Errors before an answer (network, authentication, rate limits after
the SDK's retries) propagate, and the run records them as failures to retry.
"""

from typing import Any, Final, Literal, cast

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import SecretStr

from tariff_classifier.domain.models import AbstainReason, Classification, HTSCode
from tariff_classifier.rag.answer import LlmAnswer, resolve_code
from tariff_classifier.rag.pricing import Price, cost_usd
from tariff_classifier.rag.prompt import build_messages

# What chat_model.with_structured_output(LlmAnswer, method="json_schema", include_raw=True)
# returns: {"raw": AIMessage, "parsed": LlmAnswer | None, "parsing_error": exception | None}.
StructuredModel = Runnable[list[BaseMessage], dict[str, Any]]

MODEL = "claude-haiku-5-5"
EFFORT = "medium"  # the model's default, written out so run.json records it
MAX_TOKENS = 4096  # room for thinking plus the JSON answer; a cut answer never counts
STRUCTURED_OUTPUT: Final[Literal["json_schema"]] = "json_schema"


def build_structured_model(api_key: SecretStr) -> StructuredModel:
    """Claude with native structured output: the API returns JSON in the LlmAnswer schema.

    No temperature: this model rejects any value other than the default.
    """
    chat = ChatAnthropic(model=MODEL, api_key=api_key, effort=EFFORT, max_tokens=MAX_TOKENS)
    structured = chat.with_structured_output(LlmAnswer, method=STRUCTURED_OUTPUT, include_raw=True)
    # With include_raw=True the output is always the raw/parsed/parsing_error dict, and the
    # model accepts any message list; LangChain's signature types both more loosely.
    return cast(StructuredModel, structured)


class LlmOnlyClassifier:
    def __init__(
        self,
        model: StructuredModel,
        *,
        valid_codes: frozenset[str],
        price: Price,
        invoke_config: RunnableConfig | None = None,
    ) -> None:
        self._model = model
        self._valid_codes = valid_codes
        self._price = price
        self._invoke_config = invoke_config

    def __call__(self, description: str) -> Classification:
        result = self._model.invoke(build_messages(description), config=self._invoke_config)
        raw = result.get("raw")
        usage = raw.usage_metadata if isinstance(raw, AIMessage) else None
        cost = cost_usd(
            self._price,
            usage["input_tokens"] if usage else None,
            usage["output_tokens"] if usage else None,
        )
        parsed = result.get("parsed")
        stop_reason = (
            raw.response_metadata.get("stop_reason") if isinstance(raw, AIMessage) else None
        )
        outcome: HTSCode | AbstainReason
        if stop_reason == "refusal":
            outcome = "refused"
        elif stop_reason == "max_tokens" or not isinstance(parsed, LlmAnswer):
            # LangChain repairs partial JSON, so an answer cut at max_tokens may still parse:
            # whatever it holds was never finished, so it does not count.
            outcome = "unparsable"
        else:
            outcome = resolve_code(parsed.code, self._valid_codes)
        if isinstance(outcome, HTSCode):
            return Classification(code=outcome, cost_usd=cost)
        return Classification(code=None, abstain_reason=outcome, cost_usd=cost)
