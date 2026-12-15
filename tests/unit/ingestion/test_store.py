from tariff_classifier.ingestion.store import schema_sql, vector_literal


def test_vector_literal() -> None:
    assert vector_literal([0.5, -1.0, 2.25]) == "[0.5,-1,2.25]"


def test_vector_literal_keeps_float32_precision() -> None:
    assert vector_literal([0.123456789123]) == "[0.123456789]"


def test_schema_lives_in_its_own_schema_and_revokes_public_roles() -> None:
    sql = schema_sql()
    assert "CREATE SCHEMA IF NOT EXISTS rag" in sql
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "'anon'" in sql and "'authenticated'" in sql
