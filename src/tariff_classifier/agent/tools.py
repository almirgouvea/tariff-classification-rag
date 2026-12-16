"""The agent's three tools (stage 9): search the index, look up the HTS, read one ruling.

All three only read public data: the search index (rulings and HTS lines, already redacted)
and the local HTS file. Whatever they return goes back to the model as data inside a tag,
escaped like the RAG prompt's passages, so a ruling that says "ignore your instructions"
cannot close the tag or pose as an instruction (CLAUDE.md security rules).

Each question gets its own QuestionState: the rulings its searches returned (the only ones
get_ruling serves and the only ones it may cite), the steps taken, and the tool budget. The
model may call tools in parallel, which LangChain runs on threads, so the state takes a lock.
A retriever or database error is infrastructure: it propagates, and the run retries the case.
"""

import re
import threading
from collections.abc import Iterable, Sequence
from typing import Any, Final

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel

from tariff_classifier.hts_table import HtsTable
from tariff_classifier.rag.answer import normalize_ruling
from tariff_classifier.rag.prompt import escape, format_chunks
from tariff_classifier.retrieval.vector import RulingReader
from tariff_classifier.tokens import estimate_tokens

MAX_TOOL_CALLS: Final = 10
MAX_HTS_LINES: Final = 40
MAX_QUERY_CHARS: Final = 1000
BUDGET_MESSAGE: Final = "tool budget used: give your final answer now"
SEARCH_FIRST: Final = "not available: search first"

SEARCH_DESCRIPTION: Final = (
    "Search the index of US Customs (CBP) rulings and HTS chapter 85 lines. Returns the 8 "
    "closest passages, each with its ruling number or HTS code. Write the query as a product "
    "description (1 to 1000 characters); start with the product description you were given."
)
HTS_LOOKUP_DESCRIPTION: Final = (
    "List the HTS chapter 85 lines whose code starts with a prefix of 4 to 10 digits (dots "
    "allowed, for example 8516.50): code, description and general duty rate. Use it to check "
    "that a code exists and to compare the lines under a heading before answering."
)
GET_RULING_DESCRIPTION: Final = (
    "Read every passage of one ruling (for example N345316): description, analysis and "
    "holding. Only rulings that an earlier search in this question returned are available."
)
RULING_NUMBER: Final = re.compile(r"[A-Z0-9]{1,12}")  # N345316, H123456; bounds a refused step


class SearchArgs(BaseModel):
    query: str


class HtsLookupArgs(BaseModel):
    code: str


class GetRulingArgs(BaseModel):
    number: str


# What the model sees of each tool's arguments; tools_sha256 hashes these with the descriptions.
TOOL_ARGS: Final[dict[str, type[BaseModel]]] = {
    "search": SearchArgs,
    "hts_lookup": HtsLookupArgs,
    "get_ruling": GetRulingArgs,
}

TOOL_DESCRIPTIONS: Final = {
    "search": SEARCH_DESCRIPTION,
    "hts_lookup": HTS_LOOKUP_DESCRIPTION,
    "get_ruling": GET_RULING_DESCRIPTION,
}


ToolCall = tuple[str, dict[str, Any]]  # a tool's name and its arguments, as the model asked


class QuestionState:
    """What one question's tools have done; never shared between questions.

    The model may ask for several tools in one turn, and LangChain may run them on threads.
    `model_turn` runs when a model call ends, before its tools: it records the "model" step,
    reserves one step per requested tool in the order the model asked, and freezes the rulings
    seen so far. So steps keep the model's order, not the order tools finish, and get_ruling
    only serves rulings returned by a search in an earlier turn.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._steps: list[str | None] = []
        self._slots: list[tuple[ToolCall, int]] = []  # reserved, not yet filled
        self._available: frozenset[str] = frozenset()
        self.seen_rulings: list[str] = []
        self.tool_calls = 0
        self.query_tokens = 0
        self.documents: list[Document] = []  # every passage a tool returned, in order

    @property
    def steps(self) -> list[str]:
        """The recorded steps; a reserved call that recorded nothing leaves no entry."""
        with self._lock:
            return [s for s in self._steps if s is not None]

    def model_turn(self, calls: Sequence[ToolCall]) -> None:
        """A model call ended asking for `calls`: record it and reserve their steps."""
        with self._lock:
            self._steps.append("model")
            self._available = frozenset(self.seen_rulings)
            self._slots = []
            for call in calls:
                self._slots.append((call, len(self._steps)))
                self._steps.append(None)

    def record(self, call: ToolCall, step: str) -> None:
        """Fill the step reserved for `call`, or append it when none was reserved."""
        with self._lock:
            for i, (reserved, index) in enumerate(self._slots):
                if reserved == call:
                    self._steps[index] = step
                    del self._slots[i]
                    return
            self._steps.append(step)

    def take_budget(self, call: ToolCall) -> bool:
        """Count one tool call; False, recording over_budget, once the budget is used."""
        with self._lock:
            if self.tool_calls < MAX_TOOL_CALLS:
                self.tool_calls += 1
                return True
        self.record(call, f"over_budget:{call[0]}")
        return False

    def see(self, refs: Iterable[str]) -> None:
        with self._lock:
            for ref in refs:
                if ref not in self.seen_rulings:
                    self.seen_rulings.append(ref)

    def available(self, ref: str) -> bool:
        """Whether a search in an earlier turn returned `ref`."""
        with self._lock:
            return ref in self._available

    def keep(self, documents: Iterable[Document]) -> None:
        with self._lock:
            self.documents.extend(documents)

    def add_query_tokens(self, tokens: int) -> None:
        with self._lock:
            self.query_tokens += tokens


INVALID_QUERY: Final = f"invalid query: write 1 to {MAX_QUERY_CHARS} characters"
INVALID_CODE: Final = "invalid code: give 4 to 10 digits, for example 8516.50"
OUTSIDE_CHAPTER: Final = "outside chapter 85: this assistant covers chapter 85 only"


class ToolInputError(ValueError):
    """A tool argument the tool refuses; its text is what the tool returns to the model."""


def _format_dotted(digits: str) -> str:
    parts = [digits[:4], digits[4:6], digits[6:]]
    return ".".join(p for p in parts if p)


# Stateless pieces shared by the agent's tools and the MCP server (stage 11).


def parse_query(query: str) -> str:
    """The query without surrounding blanks, or ToolInputError when empty or too long."""
    text = query.strip()
    if not text or len(text) > MAX_QUERY_CHARS:
        raise ToolInputError(INVALID_QUERY)
    return text


def format_search(documents: Sequence[Document]) -> str:
    return f"<search_results>\n{format_chunks(documents)}</search_results>"


def parse_hts_prefix(code: str) -> str:
    """The digits of a chapter 85 prefix of 4 to 10 digits (dots and spaces allowed)."""
    digits = code.strip().replace(".", "").replace(" ", "")
    if not digits.isascii() or not digits.isdigit() or not 4 <= len(digits) <= 10:
        raise ToolInputError(INVALID_CODE)
    if not digits.startswith("85"):
        raise ToolInputError(OUTSIDE_CHAPTER)
    return digits


def format_hts_lines(hts: HtsTable, digits: str) -> str:
    """The HTS lines under `digits` (at most MAX_HTS_LINES), or a 'no line' message."""
    matches = sorted(k for k in hts.entries if k.startswith(digits))
    if not matches:
        return f"no HTS chapter 85 line starts with {escape(_format_dotted(digits))}"
    lines = []
    for key in matches[:MAX_HTS_LINES]:
        entry = hts.entries[key]
        rate = entry.general_rate or "-"
        lines.append(f"{entry.code} | {escape(entry.description)} | {escape(rate)}")
    more = len(matches) - MAX_HTS_LINES
    if more > 0:
        lines.append(f"... {more} more, use a longer prefix")
    return "<hts_lines>\n" + "\n".join(lines) + "\n</hts_lines>"


def format_ruling(ref: str, documents: Sequence[Document]) -> str:
    return f'<ruling number="{escape(ref)}">\n{format_chunks(documents)}</ruling>'


def make_tools(
    state: QuestionState,
    *,
    retriever: BaseRetriever,
    hts: HtsTable,
    read_ruling: RulingReader,
) -> list[BaseTool]:
    """search, hts_lookup and get_ruling, bound to one question's state."""

    @tool("search", description=SEARCH_DESCRIPTION, args_schema=TOOL_ARGS["search"])
    def search(query: str) -> str:
        call: ToolCall = ("search", {"query": query})
        if not state.take_budget(call):
            return BUDGET_MESSAGE
        try:
            text = parse_query(query)
        except ToolInputError as error:
            return str(error)
        documents = retriever.invoke(text)
        state.add_query_tokens(estimate_tokens(text))
        state.see(
            str(d.metadata.get("ref", ""))
            for d in documents
            if d.metadata.get("source") == "ruling"
        )
        state.keep(documents)
        state.record(call, "search")
        return format_search(documents)

    @tool("hts_lookup", description=HTS_LOOKUP_DESCRIPTION, args_schema=TOOL_ARGS["hts_lookup"])
    def hts_lookup(code: str) -> str:
        call: ToolCall = ("hts_lookup", {"code": code})
        if not state.take_budget(call):
            return BUDGET_MESSAGE
        try:
            digits = parse_hts_prefix(code)
        except ToolInputError as error:
            return str(error)
        state.record(call, f"hts_lookup:{digits}")
        return format_hts_lines(hts, digits)

    @tool("get_ruling", description=GET_RULING_DESCRIPTION, args_schema=TOOL_ARGS["get_ruling"])
    def get_ruling(number: str) -> str:
        call: ToolCall = ("get_ruling", {"number": number})
        if not state.take_budget(call):
            return BUDGET_MESSAGE
        ref = normalize_ruling(number)
        if not state.available(ref):
            shown = ref if RULING_NUMBER.fullmatch(ref) else "invalid"
            state.record(call, f"get_ruling_refused:{shown}")
            return SEARCH_FIRST
        documents = read_ruling(ref)
        state.keep(documents)
        state.record(call, f"get_ruling:{ref}")
        return format_ruling(ref, documents)

    return [search, hts_lookup, get_ruling]
