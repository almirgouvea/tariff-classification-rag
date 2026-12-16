"""The MCP server's four read-only tools, through an in-memory MCP client (no network)."""

import logging
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import anyio
import psycopg
import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from mcp.client import Client
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

from tariff_classifier.agent.tools import (
    GET_RULING_DESCRIPTION,
    HTS_LOOKUP_DESCRIPTION,
    INVALID_QUERY,
    SEARCH_DESCRIPTION,
    format_hts_lines,
    format_ruling,
    format_search,
)
from tariff_classifier.api.limits import RateLimiter
from tariff_classifier.api.response import build_response
from tariff_classifier.api.service import Service
from tariff_classifier.mcp_server.server import (
    CLASSIFY_DESCRIPTION,
    GET_RULING_MCP_DESCRIPTION,
    INSTRUCTIONS,
    INVALID_DESCRIPTION,
    INVALID_RULING,
    UNAVAILABLE,
    create_server,
)
from tariff_classifier.rag.vector_rag import RagResult
from tests.unit.api.fakes import DOCS, fake_service, rag_result, table

SECRET = "postgresql://reader:SECRET@db sk-ant-SECRET"


def server(service: Service | None = None, **kwargs: Any) -> MCPServer:
    return create_server(service or fake_service(), clock=lambda: 0.0, **kwargs)


def call(srv: MCPServer, name: str, args: dict[str, Any]) -> CallToolResult:
    async def go() -> CallToolResult:
        async with Client(srv) as client:
            return await client.call_tool(name, args)

    return anyio.run(go)


def text(result: CallToolResult) -> str:
    [content] = result.content
    assert isinstance(content, TextContent)
    return content.text


def test_lists_four_read_only_tools() -> None:
    async def go() -> tuple[Any, str | None]:
        async with Client(server()) as client:
            return await client.list_tools(), client.instructions

    listed, instructions = anyio.run(go)
    assert [t.name for t in listed.tools] == ["search", "hts_lookup", "get_ruling", "classify"]
    descriptions = {t.name: t.description for t in listed.tools}
    assert descriptions["search"] == SEARCH_DESCRIPTION
    assert descriptions["hts_lookup"] == HTS_LOOKUP_DESCRIPTION
    assert descriptions["get_ruling"] == GET_RULING_MCP_DESCRIPTION
    assert descriptions["classify"] == CLASSIFY_DESCRIPTION
    for t in listed.tools:
        assert t.annotations is not None
        assert t.annotations.read_only_hint is True
        assert t.annotations.destructive_hint is False
    assert instructions == INSTRUCTIONS


def test_search_returns_the_agent_text() -> None:
    queries: list[str] = []

    def search(query: str) -> list[Document]:
        queries.append(query)
        return list(DOCS)

    srv = server(fake_service(search=search))
    result = call(srv, "search", {"query": "  a router "})
    assert not result.is_error and text(result) == format_search(list(DOCS))
    assert queries == ["a router"]
    bad = call(srv, "search", {"query": "   "})
    assert bad.is_error and INVALID_QUERY in text(bad)
    assert queries == ["a router"]


def test_hts_lookup_matches_the_agent() -> None:
    result = call(server(), "hts_lookup", {"code": "8517.62"})
    assert not result.is_error and text(result) == format_hts_lines(table(), "851762")
    outside = call(server(), "hts_lookup", {"code": "8471"})
    assert outside.is_error and "outside chapter 85" in text(outside)


def test_get_ruling() -> None:
    reads: list[str] = []

    def read(ref: str) -> list[Document]:
        reads.append(ref)
        return [d for d in DOCS if d.metadata["ref"] == ref]

    srv = server(fake_service(read_ruling=read))
    found = call(srv, "get_ruling", {"number": "n300001"})
    expected = [d for d in DOCS if d.metadata["ref"] == "N300001"]
    assert not found.is_error and text(found) == format_ruling("N300001", expected)
    missing = call(srv, "get_ruling", {"number": "N999999"})
    assert not missing.is_error and text(missing) == "N999999 is not in the index"
    garbage = call(srv, "get_ruling", {"number": "'; DROP TABLE rag.chunks"})
    assert garbage.is_error and INVALID_RULING in text(garbage)
    assert reads == ["N300001", "N999999"]


def test_classify_returns_the_api_response() -> None:
    seen: list[tuple[str, RunnableConfig | None]] = []

    def answer(description: str, config: RunnableConfig | None) -> RagResult:
        seen.append((description, config))
        return rag_result()

    service = fake_service(answer=answer, trace_config=lambda rid: {"tags": [rid]})
    srv = server(service, new_id=lambda: "id1")
    result = call(srv, "classify", {"description": "  a wifi router  "})
    assert not result.is_error
    assert result.structured_content == build_response(table(), "id1", rag_result(), 0).model_dump(
        mode="json"
    )
    assert seen == [("a wifi router", {"tags": ["id1"]})]
    for bad in ("ab", "x" * 4001):
        refused = call(srv, "classify", {"description": bad})
        assert refused.is_error and INVALID_DESCRIPTION in text(refused)
    assert len(seen) == 1


def test_classify_abstention() -> None:
    service = fake_service(answer=lambda d, c: rag_result(code=None, reason="out_of_scope"))
    result = call(server(service), "classify", {"description": "a bicycle"})
    assert result.structured_content is not None
    assert result.structured_content["abstained"] is True
    assert result.structured_content["citations"] == []


def test_rate_limit_per_tool() -> None:
    noon = datetime(2026, 12, 16, 12, tzinfo=UTC)
    service = replace(fake_service(), limiter=RateLimiter(1, 100, now=lambda: noon))
    srv = server(service)
    assert not call(srv, "classify", {"description": "a router"}).is_error
    limited = call(srv, "classify", {"description": "a router"})
    assert limited.is_error and "rate limited: try again in 60 s" in text(limited)
    assert not call(srv, "search", {"query": "a router"}).is_error
    assert call(srv, "search", {"query": "a router"}).is_error
    assert not call(srv, "hts_lookup", {"code": "8517"}).is_error


def boom(*args: Any) -> Any:
    raise RuntimeError(SECRET)


@pytest.mark.parametrize(
    ("tool", "args", "fakes"),
    [
        ("search", {"query": "a router"}, {"search": boom}),
        ("get_ruling", {"number": "N300001"}, {"read_ruling": boom}),
        ("classify", {"description": "a router"}, {"answer": boom}),
    ],
)
def test_failure_never_reaches_client_or_log(
    tool: str, args: dict[str, Any], fakes: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    result = call(server(fake_service(**fakes), new_id=lambda: "id9"), tool, args)
    assert result.is_error
    assert "internal error (request id id9)" in text(result)
    assert "SECRET" not in text(result)
    assert "RuntimeError" in caplog.text and "SECRET" not in caplog.text


def test_unavailable_database_is_reported_as_such(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)

    def down(query: str) -> list[Document]:
        raise psycopg.OperationalError(SECRET)

    result = call(server(fake_service(search=down)), "search", {"query": "a router"})
    assert result.is_error and UNAVAILABLE in text(result)
    assert "SECRET" not in text(result) and "SECRET" not in caplog.text


def test_logs_never_hold_the_description_or_query(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    srv = server()
    call(srv, "classify", {"description": "secret-product-xyz kettle"})
    call(srv, "search", {"query": "query-xyz"})
    assert "classify" in caplog.text
    assert "secret-product-xyz" not in caplog.text and "query-xyz" not in caplog.text


def test_descriptions_fit_the_mcp_tools() -> None:
    # MCP's get_ruling has no search-first gate, unlike the agent's (whose text is unchanged).
    assert "earlier search" in GET_RULING_DESCRIPTION
    assert "earlier search" not in GET_RULING_MCP_DESCRIPTION
    assert "any ruling in the index" in GET_RULING_MCP_DESCRIPTION
    assert "8- or 10-digit code" in CLASSIFY_DESCRIPTION


class Exploding:
    @property
    def metadata(self) -> Any:
        raise RuntimeError(SECRET)

    page_content = "x"


class ExplodingTable(type(table())):  # type: ignore[misc]
    def entry(self, code: Any) -> Any:
        raise RuntimeError(SECRET)


def test_formatting_failures_are_generic(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    srv = server(fake_service(search=lambda q: [Exploding()]), new_id=lambda: "id7")  # type: ignore[list-item]
    result = call(srv, "search", {"query": "a router"})
    assert result.is_error and "internal error (request id id7)" in text(result)
    base = table()
    hts = ExplodingTable(codes=base.codes, sha256=base.sha256, entries=base.entries)
    srv = server(replace(fake_service(), hts=hts), new_id=lambda: "id8")
    result = call(srv, "classify", {"description": "a router"})
    assert result.is_error and "internal error (request id id8)" in text(result)
    assert "SECRET" not in caplog.text and "Traceback" not in caplog.text
