"""The classify answer as clients see it, shared by the HTTP service and the MCP server."""

from tariff_classifier.api.response import build_response

from .fakes import rag_result, table


def test_build_response_uses_the_hts_line() -> None:
    response = build_response(table(), "id1", rag_result(), 42)
    assert response.request_id == "id1" and response.latency_ms == 42
    assert response.code == "8517.62.00" and response.abstained is False
    assert response.hts is not None and response.hts.general_rate == "Free"
    [citation] = response.citations
    assert citation.ruling == "N300001"
    assert citation.passages == [
        "The router forwards data packets.",
        "It is classified in 8517.62.00.",
    ]


def test_build_response_for_an_abstention() -> None:
    response = build_response(table(), "id2", rag_result(code=None, reason="out_of_scope"), 7)
    assert response.abstained is True and response.abstain_reason == "out_of_scope"
    assert response.hts is None and response.citations == [] and response.code is None
