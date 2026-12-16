"""Classify a product with a tool-using agent (stage 9), measured against the fixed chain.

LangChain's create_agent runs the loop: the model calls search, hts_lookup and get_ruling as
it sees fit and ends with an answer in the RagAnswer schema, through the API's native
structured output. A new graph is built per question, with tools bound to that question's
state, so nothing leaks between questions.

Billing follows the chain's rule: once the provider has answered, nothing raises. A callback
ledger records every model call's usage and stop reason, because create_agent raises on a
final answer that does not parse and its messages are lost with the exception. A refusal in
any turn, an unreadable answer, the model-call limit or an invented code become abstentions
that carry the cost. A tool's retriever or database error is infrastructure and propagates:
the run records the class and --resume retries the case.
"""

import threading
from dataclasses import dataclass
from typing import Any, Final

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.structured_output import ProviderStrategy, StructuredOutputError
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig

from tariff_classifier.agent.prompt import AGENT_SYSTEM_PROMPT, build_agent_messages
from tariff_classifier.agent.tools import QuestionState, make_tools
from tariff_classifier.domain.models import AbstainReason, Classification, HTSCode
from tariff_classifier.hts_table import HtsTable
from tariff_classifier.rag.answer import RagAnswer, resolve_code, valid_citations
from tariff_classifier.rag.pricing import Price, cost_usd
from tariff_classifier.retrieval.vector import RulingReader

MAX_MODEL_CALLS: Final = 8
# LangGraph counts nodes, not model calls: 8 model calls with their tool and middleware nodes
# stay far below this, so the model-call limit is what ends a long question.
RECURSION_LIMIT: Final = 100


@dataclass(frozen=True)
class AgentResult:
    """The answer and every passage the tools returned for it."""

    classification: Classification
    documents: tuple[Document, ...]


class CallLedger(BaseCallbackHandler):
    """Usage and stop reason of every model call in one question, and a "model" step each."""

    def __init__(self, state: QuestionState) -> None:
        self._state = state
        self._lock = threading.Lock()
        self.usage: list[tuple[int, int]] = []
        self.stop_reasons: list[str | None] = []

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        message = None
        for generations in response.generations:
            for generation in generations:
                if isinstance(generation, ChatGeneration) and isinstance(
                    generation.message, AIMessage
                ):
                    message = generation.message
        usage = message.usage_metadata if message is not None else None
        stop = message.response_metadata.get("stop_reason") if message is not None else None
        with self._lock:
            if usage:
                self.usage.append((usage["input_tokens"], usage["output_tokens"]))
            self.stop_reasons.append(stop)
        calls = [(c["name"], c["args"]) for c in message.tool_calls] if message is not None else []
        self._state.model_turn(calls)

    def tokens(self) -> tuple[int | None, int | None]:
        """Input and output tokens summed over the calls that reported usage."""
        if not self.usage:
            return None, None
        return sum(i for i, _ in self.usage), sum(o for _, o in self.usage)

    def cost(self, price: Price) -> float | None:
        costs = [cost_usd(price, i, o) for i, o in self.usage]
        known = [c for c in costs if c is not None]
        return sum(known) if known else None


class AgentClassifier:
    def __init__(
        self,
        chat: BaseChatModel,
        *,
        retriever: BaseRetriever,
        hts: HtsTable,
        read_ruling: RulingReader,
        price: Price,
        query_price_per_mtok: float,
        invoke_config: RunnableConfig | None = None,
    ) -> None:
        self._chat = chat
        self._retriever = retriever
        self._hts = hts
        self._read_ruling = read_ruling
        self._price = price
        self._query_price_per_mtok = query_price_per_mtok
        self._invoke_config = invoke_config

    def __call__(self, description: str) -> Classification:
        return self.answer(description).classification

    def answer(self, description: str, config: RunnableConfig | None = None) -> AgentResult:
        """Classify with the tools; `config` replaces the constructor's (tracing)."""
        state = QuestionState()
        tools = make_tools(
            state, retriever=self._retriever, hts=self._hts, read_ruling=self._read_ruling
        )
        agent = create_agent(
            self._chat,
            tools,
            system_prompt=AGENT_SYSTEM_PROMPT,
            response_format=ProviderStrategy(RagAnswer),
            middleware=[ModelCallLimitMiddleware(run_limit=MAX_MODEL_CALLS, exit_behavior="end")],
        )
        ledger = CallLedger(state)
        base = config if config is not None else self._invoke_config
        callbacks = [*_callbacks(base), ledger]
        run_config: RunnableConfig = {
            **(base or {}),
            "callbacks": callbacks,
            "recursion_limit": RECURSION_LIMIT,
        }
        # The system prompt is the agent's; LangGraph types its input state narrowly.
        payload: Any = {"messages": build_agent_messages(description)[1:]}
        parsed: RagAnswer | None = None
        outcome: HTSCode | AbstainReason
        try:
            output = agent.invoke(payload, config=run_config)
        except StructuredOutputError:
            outcome = "unparsable"
        else:
            response = output.get("structured_response")
            if isinstance(response, RagAnswer):
                parsed = response
                outcome = resolve_code(response.code, self._hts.codes)
            else:
                outcome = "step_limit"
        if "refusal" in ledger.stop_reasons:
            outcome, parsed = "refused", None
        elif outcome != "step_limit" and "max_tokens" in ledger.stop_reasons[-1:]:
            # A cut final answer is unparsable; a cut tool turn that ends at the call limit is
            # still the limit's doing.
            outcome, parsed = "unparsable", None
        llm_cost = ledger.cost(self._price)
        query_cost = state.query_tokens * self._query_price_per_mtok / 1_000_000
        cost = llm_cost + query_cost if llm_cost is not None else None
        steps = tuple(state.steps)
        documents = tuple(state.documents)
        tokens_in, tokens_out = ledger.tokens()
        tokens = {"input_tokens": tokens_in, "output_tokens": tokens_out}
        if not isinstance(outcome, HTSCode):
            abstained = Classification(
                code=None, abstain_reason=outcome, cost_usd=cost, steps=steps, **tokens
            )
            return AgentResult(abstained, documents)
        cited = valid_citations(parsed.cited_rulings if parsed else [], state.seen_rulings)
        answered = Classification(
            code=outcome, cited_rulings=cited, cost_usd=cost, steps=steps, **tokens
        )
        return AgentResult(answered, documents)


def _callbacks(config: RunnableConfig | None) -> list[Any]:
    """The handlers already in `config` (tracing), as a list."""
    found = (config or {}).get("callbacks")
    if found is None:
        return []
    if isinstance(found, list):
        return list(found)
    return list(getattr(found, "handlers", []))
