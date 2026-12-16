"""Classify a product with an LLM alone, no retrieval: the baseline the RAG stages must beat.

Once the provider has answered, the call is billed, so the classifier never raises after
that point: a refusal, an unreadable answer or an invented code becomes an abstention that
still carries the cost. Errors before an answer (network, authentication, rate limits after
the SDK's retries) propagate, and the run records them as failures to retry.
"""

from typing import Any, Final, Literal, cast

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import BaseModel, SecretStr

from tariff_classifier.domain.models import Classification, HTSCode
from tariff_classifier.rag.answer import LlmAnswer, read_answer, usage_tokens
from tariff_classifier.rag.pricing import Price
from tariff_classifier.rag.prompt import build_messages

# What chat_model.with_structured_output(LlmAnswer, method="json_schema", include_raw=True)
# returns: {"raw": AIMessage, "parsed": LlmAnswer | None, "parsing_error": exception | None}.
StructuredModel = Runnable[list[BaseMessage], dict[str, Any]]

MODEL = "claude-haiku-5-5"
EFFORT = "medium"  # the model's default, written out so run.json records it
MAX_TOKENS = 4096  # room for thinking plus the JSON answer; a cut answer never counts
STRUCTURED_OUTPUT: Final[Literal["json_schema"]] = "json_schema"
# Stage 8: a hung call fails after 30 s; two retries (SDK backoff) on connection errors, 429 and
# 5xx. Recorded in run.json because they change which questions get an answer.
TIMEOUT_S: Final = 30.0
MAX_RETRIES: Final = 2


def build_chat_model(api_key: SecretStr) -> ChatAnthropic:
    """Claude Haiku 5.5 as every stage uses it. No temperature: the model rejects any value
    other than the default."""
    return ChatAnthropic(
        model=MODEL,
        api_key=api_key,
        effort=EFFORT,
        max_tokens=MAX_TOKENS,
        timeout=TIMEOUT_S,
        max_retries=MAX_RETRIES,
    )


def build_structured_model(
    api_key: SecretStr, schema: type[BaseModel] = LlmAnswer
) -> StructuredModel:
    """Claude with native structured output: the API returns JSON in the LlmAnswer schema."""
    chat = build_chat_model(api_key)
    structured = chat.with_structured_output(schema, method=STRUCTURED_OUTPUT, include_raw=True)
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
        outcome, _, cost = read_answer(result, LlmAnswer, self._valid_codes, self._price)
        tokens_in, tokens_out = usage_tokens(result)
        tokens = {"input_tokens": tokens_in, "output_tokens": tokens_out}
        if isinstance(outcome, HTSCode):
            return Classification(code=outcome, cost_usd=cost, **tokens)
        return Classification(code=None, abstain_reason=outcome, cost_usd=cost, **tokens)
