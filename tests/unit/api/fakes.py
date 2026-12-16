"""Fakes for the API tests: a Service built from canned answers, never a database or a model."""

from collections.abc import Callable
from datetime import UTC, datetime

from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig

from tariff_classifier.api.service import Service
from tariff_classifier.domain.models import AbstainReason, Classification, HTSCode
from tariff_classifier.hts_table import HtsEntry, HtsTable
from tariff_classifier.rag.vector_rag import RagResult
from tariff_classifier.retrieval.vector import RulingReader

BUILT = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
COLLECTION = "sections__voyage-4-large"


def chunk(ref: str, text: str, source: str = "ruling", url: str | None = None) -> Document:
    return Document(page_content=text, metadata={"ref": ref, "source": source, "url": url})


DOCS = (
    chunk(
        "N300001", "The router forwards data packets.", url="https://rulings.cbp.gov/ruling/N300001"
    ),
    chunk("8517.62.00", "HTS 8517.62.00: Machines for data", source="hts"),
    chunk(
        "N300001", "It is classified in 8517.62.00.", url="https://rulings.cbp.gov/ruling/N300001"
    ),
    chunk("N300002", "A modem.", url=None),
)


def rag_result(
    code: str | None = "8517.62.00",
    cited: tuple[str, ...] = ("N300001",),
    reason: AbstainReason | None = None,
    cost: float | None = 0.0007,
) -> RagResult:
    classification = Classification(
        code=HTSCode.parse(code) if code else None,
        cited_rulings=cited if code else (),
        abstain_reason=reason,
        cost_usd=cost,
    )
    return RagResult(classification, DOCS)


def table() -> HtsTable:
    entry = HtsEntry(
        code=HTSCode.parse("8517.62.00"),
        description="Telephone sets > Machines for the reception of data",
        general_rate="Free",
    )
    return HtsTable(
        codes=frozenset({"85176200", "85176999"}), sha256="x", entries={"85176200": entry}
    )


def healthy() -> tuple[str, datetime]:
    return COLLECTION, BUILT


def nothing() -> None:
    return None


def fake_service(
    answer: Callable[[str, RunnableConfig | None], RagResult] | None = None,
    health: Callable[[], tuple[str, datetime]] = healthy,
    trace_config: Callable[[str], RunnableConfig | None] = lambda request_id: None,
    search: Callable[[str], list[Document]] | None = None,
    read_ruling: RulingReader | None = None,
) -> Service:
    return Service(
        answer=answer or (lambda description, config: rag_result()),
        hts=table(),
        health=health,
        trace_config=trace_config,
        close=nothing,
        search=search or (lambda query: list(DOCS)),
        read_ruling=read_ruling or (lambda ref: [d for d in DOCS if d.metadata["ref"] == ref]),
    )
