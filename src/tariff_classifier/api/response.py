"""The classify answer as clients see it, shared by the HTTP service and the MCP server."""

from typing import Final

from tariff_classifier.api.schemas import Citation, ClassifyResponse, HtsInfo
from tariff_classifier.hts_table import HtsTable
from tariff_classifier.rag.vector_rag import RagResult

CROSS_URL: Final = "https://rulings.cbp.gov/ruling/{ruling}"


def citations(result: RagResult) -> list[Citation]:
    """Each cited ruling with the passages of it that were retrieved, in retrieval order."""
    out = []
    for ruling in result.classification.cited_rulings:
        chunks = [
            d
            for d in result.documents
            if d.metadata.get("source") == "ruling" and d.metadata.get("ref") == ruling
        ]
        url = next((str(d.metadata["url"]) for d in chunks if d.metadata.get("url")), None)
        out.append(
            Citation(
                ruling=ruling,
                url=url or CROSS_URL.format(ruling=ruling),
                passages=[d.page_content for d in chunks],
            )
        )
    return out


def build_response(
    hts: HtsTable, request_id: str, result: RagResult, latency_ms: int
) -> ClassifyResponse:
    c = result.classification
    entry = hts.entry(c.code) if c.code is not None else None
    return ClassifyResponse(
        request_id=request_id,
        code=str(c.code) if c.code is not None else None,
        abstained=c.code is None,
        abstain_reason=c.abstain_reason,
        hts=HtsInfo(description=entry.description, general_rate=entry.general_rate)
        if entry
        else None,
        citations=citations(result),
        cost_usd=c.cost_usd,
        latency_ms=latency_ms,
    )
