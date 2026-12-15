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
