"""The MCP server end to end on the compose database, through the read-only role (no keys).

The model and the embeddings are fakes (rule 6); the pool, the role, the search and ruling SQL
and the MCP protocol (an in-memory client) are real.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp.client import Client
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent

from tariff_classifier.api.service import load_service
from tariff_classifier.mcp_server.server import create_server
from tests.integration.service_setup import BUILD, settings

pytestmark = pytest.mark.integration


@pytest.fixture
def server(reader: str, data_dir: Path) -> Iterator[MCPServer]:
    service = load_service(settings(reader), data_dir, build=BUILD)
    try:
        yield create_server(service)
    finally:
        service.close()


def call(srv: MCPServer, name: str, args: dict[str, Any]) -> CallToolResult:
    async def go() -> CallToolResult:
        async with Client(srv) as client:
            return await client.call_tool(name, args)

    return anyio.run(go)


def text(result: CallToolResult) -> str:
    [content] = result.content
    assert isinstance(content, TextContent)
    return content.text


def test_search_through_reader_role(server: MCPServer) -> None:
    result = call(server, "search", {"query": "a laptop charger"})
    assert not result.is_error
    assert "N300001" in text(result) and "8504.40.95" in text(result)


def test_get_ruling_reads_the_index(server: MCPServer) -> None:
    found = call(server, "get_ruling", {"number": "N300001"})
    assert "A charger for laptops converts AC to DC." in text(found)
    missing = call(server, "get_ruling", {"number": "N999999"})
    assert not missing.is_error and text(missing) == "N999999 is not in the index"


def test_classify_through_reader_role(server: MCPServer) -> None:
    result = call(server, "classify", {"description": "a laptop charger"})
    assert not result.is_error and result.structured_content is not None
    assert result.structured_content["code"] == "8504.40.95"
    assert [c["ruling"] for c in result.structured_content["citations"]] == ["N300001"]
