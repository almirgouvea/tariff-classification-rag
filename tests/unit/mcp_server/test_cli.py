"""Starting the MCP server: settings errors, closing, and a real stdio session (rule 7)."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters
from mcp.server.mcpserver import MCPServer
from mcp.types import TextContent
from pydantic import SecretStr

from tariff_classifier.api.service import Service
from tariff_classifier.config import ServiceSettings
from tariff_classifier.errors import ConfigurationError
from tariff_classifier.mcp_server.cli import main
from tests.unit.api.fakes import fake_service

REPO = Path(__file__).resolve().parents[3]


def no_reader_settings() -> ServiceSettings:
    return ServiceSettings(_env_file=None, anthropic_api_key=SecretStr("sk-ant-SECRET"))


def test_missing_settings_one_line_no_secret(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("READER_DATABASE_URL", raising=False)
    assert main(load_settings=no_reader_settings) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert len(err.strip().splitlines()) == 1
    assert "READER_DATABASE_URL" in err
    assert "SECRET" not in err and "Traceback" not in err


def test_configuration_error_exits_1(capsys: pytest.CaptureFixture[str]) -> None:
    def load(settings: ServiceSettings, data_dir: Path) -> Service:
        raise ConfigurationError("cannot reach the database at READER_DATABASE_URL")

    settings = ServiceSettings(_env_file=None, reader_database_url=SecretStr("postgresql://x"))
    assert main(load_settings=lambda: settings, load=load) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.strip() == "error: cannot reach the database at READER_DATABASE_URL"


def test_serves_and_closes() -> None:
    closed: list[bool] = []
    served: list[str] = []
    settings = ServiceSettings(_env_file=None, reader_database_url=SecretStr("postgresql://x"))

    def load(s: ServiceSettings, data_dir: Path) -> Service:
        service = fake_service()
        object.__setattr__(service, "close", lambda: closed.append(True))
        return service

    def serve(server: MCPServer) -> None:
        served.append(server.name)

    assert main(load_settings=lambda: settings, load=load, serve=serve) == 0
    assert served == ["tariff-classifier"] and closed == [True]

    def interrupted(server: MCPServer) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        main(load_settings=lambda: settings, load=load, serve=interrupted)
    assert closed == [True, True]


def test_stdio_session_end_to_end() -> None:
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "tests.unit.mcp_server.stdio_fake"], cwd=str(REPO)
    )

    async def go() -> tuple[list[str], Any, Any]:
        async with Client(params) as client:
            listed = await client.list_tools()
            lookup = await client.call_tool("hts_lookup", {"code": "8517.62"})
            classified = await client.call_tool("classify", {"description": "a wifi router"})
            return [t.name for t in listed.tools], lookup, classified

    names, lookup, classified = anyio.run(go)
    assert names == ["search", "hts_lookup", "get_ruling", "classify"]
    [content] = lookup.content
    assert isinstance(content, TextContent) and content.text.startswith("<hts_lines>")
    assert classified.structured_content["code"] == "8517.62.00"


def test_module_runs_and_fails_cleanly(tmp_path: Path) -> None:
    keep = ("PATH", "SYSTEMROOT", "SystemRoot", "TEMP", "TMP", "HOME", "USERPROFILE")
    env = {k: v for k, v in os.environ.items() if k in keep}
    env["ANTHROPIC_API_KEY"] = "sk-ant-SECRET"
    done = subprocess.run(
        [sys.executable, "-m", "tariff_classifier.mcp_server"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        timeout=60,
    )
    assert done.returncode == 1
    assert done.stdout == b""
    assert b"READER_DATABASE_URL" in done.stderr
    assert b"SECRET" not in done.stderr and b"Traceback" not in done.stderr


SETTINGS = ServiceSettings(_env_file=None, reader_database_url=SecretStr("postgresql://x"))


def test_unexpected_startup_error_is_one_line(capsys: pytest.CaptureFixture[str]) -> None:
    def load(settings: ServiceSettings, data_dir: Path) -> Service:
        raise RuntimeError("postgresql://u:SECRET@h")

    assert main(load_settings=lambda: SETTINGS, load=load) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.strip() == "error: the server could not start (RuntimeError)"


def test_serve_failure_is_one_line_and_closes(capsys: pytest.CaptureFixture[str]) -> None:
    closed: list[bool] = []

    def load(s: ServiceSettings, data_dir: Path) -> Service:
        service = fake_service()
        object.__setattr__(service, "close", lambda: closed.append(True))
        return service

    def serve(server: MCPServer) -> None:
        raise RuntimeError("sk-ant-SECRET")

    assert main(load_settings=lambda: SETTINGS, load=load, serve=serve) == 1
    out, err = capsys.readouterr()
    assert out == "" and closed == [True]
    assert err.strip() == "error: the server stopped (RuntimeError)"


def test_library_info_logs_stay_quiet() -> None:
    # MCPServer configures the root logger; library INFO lines (Voyage logs a provider's error
    # detail at INFO) must stay off stderr, while the server's own lines still reach it.
    code = (
        "import logging\n"
        "from tariff_classifier.mcp_server.cli import configure_logging\n"
        "from tariff_classifier.mcp_server.server import create_server, log\n"
        "from tests.unit.api.fakes import fake_service\n"
        "create_server(fake_service())\n"
        "configure_logging()\n"
        "logging.getLogger('voyage').info('voyage-detail-LEAK')\n"
        "logging.getLogger('httpx').info('httpx-LEAK')\n"
        "log.info('ours-visible')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout == ""
    assert "ours-visible" in done.stderr and "LEAK" not in done.stderr
