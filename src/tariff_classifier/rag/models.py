"""The models the vector RAG can run on (stage 10), and how to call the ones outside Anthropic.

Claude Haiku 5.5 stays the default and is built as before (`llm_only.build_structured_model`).
The NVIDIA trial models are open-weight models served by an OpenAI-format API. LangChain's
`ChatNVIDIA.with_structured_output` cannot return the raw message, which carries the token
counts and the stop reason, so `nvidia_structured` asks for strict JSON-schema output itself
and parses the answer, returning the same raw/parsed/parsing_error dict as the Claude path.
"""

from dataclasses import dataclass
from typing import Any, Final, Literal

from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from pydantic import BaseModel, ValidationError

from tariff_classifier.config import ProviderSettings
from tariff_classifier.errors import ConfigurationError
from tariff_classifier.rag.llm_only import (
    EFFORT,
    MAX_RETRIES,
    MAX_TOKENS,
    MODEL,
    STRUCTURED_OUTPUT,
    TIMEOUT_S,
    StructuredModel,
)
from tariff_classifier.rag.pricing import PRICES, Price

Provider = Literal["anthropic", "nvidia"]


@dataclass(frozen=True)
class ModelSpec:
    """One model as a run uses it; every field but the key goes into run.json."""

    model_id: str
    provider: Provider
    price: Price
    max_tokens: int
    timeout_s: float
    max_retries: int
    effort: str
    structured_output: str
    price_note: str | None = None


DEFAULT_MODEL: Final = MODEL


# NVIDIA trial models reason before answering, so the output limit is generous (a free model
# should never lose an answer to it) and the timeout long (one call took 39 s in the probe).
# The NVIDIA client does not retry; a failed call is a case error that --resume repeats.
def _nvidia_trial(model_id: str) -> ModelSpec:
    return ModelSpec(
        model_id=model_id,
        provider="nvidia",
        price=Price(input_per_mtok=0.0, output_per_mtok=0.0),
        max_tokens=16384,
        timeout_s=300.0,
        max_retries=0,
        effort="provider default",
        structured_output="response_format json_schema strict",
        price_note="NVIDIA trial, free",
    )


MODELS: Final[dict[str, ModelSpec]] = {
    MODEL: ModelSpec(
        model_id=MODEL,
        provider="anthropic",
        price=PRICES[MODEL],
        max_tokens=MAX_TOKENS,
        timeout_s=TIMEOUT_S,
        max_retries=MAX_RETRIES,
        effort=EFFORT,
        structured_output=STRUCTURED_OUTPUT,
    ),
    "nvidia/nemotron-3.5-lightning-30b-a3b": _nvidia_trial("nvidia/nemotron-3.5-lightning-30b-a3b"),
    "qwen/qwen4-35b-a3b": _nvidia_trial("qwen/qwen4-35b-a3b"),
}


def _text(message: BaseMessage) -> str:
    """The answer text: a string, or the text blocks of a list, joined."""
    if isinstance(message.content, str):
        return message.content
    parts: list[str] = []
    for block in message.content:
        if isinstance(block, str):
            parts.append(block)
        elif block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def nvidia_structured(
    chat: Runnable[list[BaseMessage], BaseMessage], schema: type[BaseModel]
) -> StructuredModel:
    """Call `chat` and parse its JSON answer into `schema`, keeping the raw message.

    Never raises once the provider has answered: an unreadable answer is `parsed=None` with
    the error, and `read_answer` turns it into an abstention that carries the cost.
    """

    def parse(message: BaseMessage) -> dict[str, Any]:
        try:
            parsed = schema.model_validate_json(_text(message).strip())
        except ValidationError as error:
            return {"raw": message, "parsed": None, "parsing_error": error}
        return {"raw": message, "parsed": parsed, "parsing_error": None}

    return chat | RunnableLambda(parse)


def build_nvidia_model(
    spec: ModelSpec, settings: ProviderSettings, schema: type[BaseModel]
) -> StructuredModel:
    """A NVIDIA trial model with strict JSON-schema output in `schema`."""
    if settings.nvidia_api_key is None:
        raise ConfigurationError("NVIDIA_API_KEY is not set: add it to .env")
    chat = ChatNVIDIA(
        model=spec.model_id,
        api_key=settings.nvidia_api_key.get_secret_value(),
        max_completion_tokens=spec.max_tokens,
        timeout=spec.timeout_s,
        usage_telemetry_enabled=False,
    )
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "schema": schema.model_json_schema(),
            "strict": True,
        },
    }
    return nvidia_structured(chat.bind(response_format=response_format), schema)
