"""`python -m tariff_classifier.mcp_server`: serve the MCP server over stdio.

The client starts this process and talks to it on stdin/stdout, so stdout carries only the
protocol: logs and startup errors go to stderr. A startup error is one line that names what to
fix, never a value from the environment and never a traceback (rule 7).
"""

import logging
import sys
from collections.abc import Callable
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from pydantic import ValidationError

from tariff_classifier.api.service import Service, load_service
from tariff_classifier.config import ServiceSettings
from tariff_classifier.errors import ConfigurationError
from tariff_classifier.mcp_server.server import create_server, log


def _serve_stdio(server: MCPServer) -> None:
    server.run("stdio")


def configure_logging() -> None:
    if not log.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(levelname)-9s %(message)s"))
        log.addHandler(handler)
    log.setLevel(logging.INFO)


def main(
    *,
    data_dir: Path = Path("data"),
    load_settings: Callable[[], ServiceSettings] = ServiceSettings,
    load: Callable[[ServiceSettings, Path], Service] = load_service,
    serve: Callable[[MCPServer], None] = _serve_stdio,
) -> int:
    configure_logging()
    try:
        service = load(load_settings(), data_dir)
    except ValidationError as error:
        # Field names only; Settings hides the inputs (rule 7).
        fields = ", ".join(str(e["loc"][0]).upper() for e in error.errors() if e["loc"])
        print(
            f"configuration is missing or invalid ({fields}): copy .env.example to .env "
            "and fill it in",
            file=sys.stderr,
        )
        return 1
    except ConfigurationError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    try:
        serve(create_server(service))
    finally:
        service.close()
    return 0
