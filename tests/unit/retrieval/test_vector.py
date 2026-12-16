import traceback
from typing import Any

import psycopg
import pytest

from tariff_classifier.retrieval.errors import RetrievalError
from tariff_classifier.retrieval.vector import UNREACHABLE, connect_readonly

SENTINEL = "sentinel-secret-81c2"


def test_unreachable_database_leaks_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_: Any, **__: Any) -> Any:
        raise psycopg.OperationalError(f"password={SENTINEL} host=db.example")

    monkeypatch.setattr(psycopg, "connect", refuse)
    with pytest.raises(RetrievalError) as info:
        connect_readonly(f"postgresql://user:{SENTINEL}@db.example/postgres")
    assert str(info.value) == UNREACHABLE
    assert SENTINEL not in "".join(traceback.format_exception(info.value))


class RecordingConn:
    """Records the SQL and parameters; answers with one ruling chunk row."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    def execute(self, query: str, params: Any = None) -> Any:
        self.calls.append((query, params))
        row = (7, "text", "analysis", "ruling", "N300001", ["8504.40.9580"], None, True, None, 0.0)
        return type("Cursor", (), {"fetchall": lambda self: [row]})()


def test_read_ruling_chunks_passes_ref_as_parameter() -> None:
    from tariff_classifier.retrieval.vector import read_ruling_chunks

    conn = RecordingConn()
    hostile = "N1' OR '1'='1"
    docs = read_ruling_chunks(conn, "c1", hostile)  # type: ignore[arg-type]
    [(query, params)] = conn.calls
    assert hostile not in query and "c1" not in query
    assert params == ("c1", hostile)
    assert [d.metadata["ref"] for d in docs] == ["N300001"]
    assert docs[0].metadata["section"] == "analysis"
