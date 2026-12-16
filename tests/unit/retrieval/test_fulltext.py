"""The full-text retriever's SQL, with a fake connection: the question is only a parameter."""

from typing import Any, Self

from tariff_classifier.retrieval.fulltext import PgFullTextRetriever

QUESTION = "wireless charger'; DROP TABLE x --"


class FakeConnection:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def execute(self, sql: str, params: tuple[Any, ...]) -> "FakeConnection":
        self.calls.append((sql, params))
        return self

    def fetchall(self) -> list[tuple[Any, ...]]:
        return []


def test_question_is_only_a_parameter() -> None:
    conn = FakeConnection()
    retriever = PgFullTextRetriever(
        connect=lambda: conn,
        collection="c1",
        k=5,
        sources="rulings",
    )
    assert retriever.invoke(QUESTION) == []
    [(sql, params)] = conn.calls
    assert "plainto_tsquery('english', %s)" in sql
    assert "wireless" not in sql and "DROP" not in sql
    assert params == (QUESTION, "c1", "rulings", 5)
