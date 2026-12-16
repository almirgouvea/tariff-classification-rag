"""Serves the MCP server over stdio on a fake service: no keys, no network (a test helper).

Run as `python -m tests.unit.mcp_server.stdio_fake` from the repository root.
"""

from tariff_classifier.mcp_server.server import create_server
from tests.unit.api.fakes import fake_service

if __name__ == "__main__":
    create_server(fake_service()).run("stdio")
