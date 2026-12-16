from collections.abc import Iterator, Sequence
from datetime import UTC, date, datetime

import psycopg
import pytest
from psycopg import sql

from tariff_classifier.ingestion.chunking import ChunkDraft
from tariff_classifier.ingestion.corpus import DocumentDraft
from tariff_classifier.ingestion.errors import IngestError
from tariff_classifier.ingestion.store import (
    CollectionInfo,
    apply_schema,
    collection_counts,
    rebuild_collection,
    searchable_counts,
)

pytestmark = pytest.mark.integration


def chunk(section: str, position: int, text: str) -> ChunkDraft:
    return ChunkDraft.model_validate(
        {"section": section, "position": position, "text": text, "tokens": len(text) // 4 + 1}
    )


DOCS = (
    DocumentDraft(
        source="ruling",
        ref="N300001",
        ruling_date=date(2025, 5, 2),
        codes=("8504.40.9580",),
        codes_current=True,
        title="The tariff classification of a desk charger from China",
        url="https://rulings.cbp.gov/ruling/N300001",
        chunks=(chunk("description", 0, "A desk charger."), chunk("holding", 1, "8504.40.9580")),
    ),
    DocumentDraft(
        source="hts",
        ref="8504.40.9580",
        ruling_date=None,
        codes=("8504.40.9580",),
        codes_current=True,
        title="HTS 8504.40.9580: static converters",
        url=None,
        chunks=(chunk("hts_line", 0, "HTS 8504.40.9580: static converters"),),
    ),
)


def info(name: str, dims: int) -> CollectionInfo:
    return CollectionInfo(
        name=name,
        chunking="sections",
        embedding_model="fake",
        dimensions=dims,
        built_at=datetime(2026, 12, 15, tzinfo=UTC),
        inputs_sha256="0" * 64,
    )


def vectors(docs: Sequence[DocumentDraft], dims: int) -> list[list[float]]:
    count = sum(len(d.chunks) for d in docs)
    return [[float(i + 1)] * dims for i in range(count)]


@pytest.fixture
def conn(database_url: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(database_url, autocommit=True) as connection:
        apply_schema(connection)
        yield connection


def test_schema_is_idempotent(conn: psycopg.Connection) -> None:
    apply_schema(conn)
    apply_schema(conn)


def test_schema_accepts_window_chunks_after_reapplying(conn: psycopg.Connection) -> None:
    apply_schema(conn)
    apply_schema(conn)
    docs = (DOCS[0].model_copy(update={"chunks": (chunk("window", 0, "A desk charger."),)}),)
    rebuild_collection(conn, info("t_window", 3), docs, vectors(docs, 3), frozenset())
    assert collection_counts(conn, "t_window") == {"documents": 1, "window": 1}


def test_rebuild_writes_documents_and_chunks(conn: psycopg.Connection) -> None:
    rebuild_collection(conn, info("t_write", 3), DOCS, vectors(DOCS, 3), frozenset())
    assert collection_counts(conn, "t_write") == {
        "documents": 2,
        "description": 1,
        "holding": 1,
        "hts_line": 1,
    }
    row = conn.execute(
        "SELECT vector_dims(embedding) FROM rag.chunks WHERE collection = %s LIMIT 1",
        ("t_write",),
    ).fetchone()
    assert row == (3,)


def test_rebuild_replaces_only_its_collection(conn: psycopg.Connection) -> None:
    rebuild_collection(conn, info("t_a", 3), DOCS, vectors(DOCS, 3), frozenset())
    rebuild_collection(conn, info("t_b", 3), DOCS, vectors(DOCS, 3), frozenset())
    rebuild_collection(conn, info("t_a", 3), DOCS[:1], vectors(DOCS[:1], 3), frozenset())
    assert collection_counts(conn, "t_a")["documents"] == 1
    assert collection_counts(conn, "t_b")["documents"] == 2


def test_failed_rebuild_keeps_previous_version(conn: psycopg.Connection) -> None:
    rebuild_collection(conn, info("t_keep", 3), DOCS, vectors(DOCS, 3), frozenset())
    bad = [*vectors(DOCS, 3)[:-1], [1.0, 2.0]]  # last vector has the wrong size
    with pytest.raises(IngestError):
        rebuild_collection(conn, info("t_keep", 3), DOCS, bad, frozenset())
    assert collection_counts(conn, "t_keep")["documents"] == 2


def test_excluded_ruling_rolls_everything_back(conn: psycopg.Connection) -> None:
    rebuild_collection(conn, info("t_excl", 3), DOCS, vectors(DOCS, 3), frozenset())
    with pytest.raises(IngestError, match="N300001"):
        rebuild_collection(
            conn, info("t_excl", 3), DOCS[:1], vectors(DOCS[:1], 3), frozenset({"N300001"})
        )
    assert collection_counts(conn, "t_excl")["documents"] == 2


def test_public_roles_cannot_read_or_write(conn: psycopg.Connection) -> None:
    for role in ("anon", "authenticated"):
        conn.execute(
            sql.SQL(
                "DO $$ BEGIN CREATE ROLE {} NOLOGIN; "
                "EXCEPTION WHEN duplicate_object THEN NULL; END $$"
            ).format(sql.Identifier(role))
        )
    conn.execute("GRANT USAGE ON SCHEMA rag TO anon")
    conn.execute("GRANT SELECT, INSERT ON rag.chunks TO anon")
    apply_schema(conn)
    for role in ("anon", "authenticated"):
        row = conn.execute(
            "SELECT has_schema_privilege(%s, 'rag', 'USAGE'), "
            "has_table_privilege(%s, 'rag.chunks', 'SELECT,INSERT')",
            (role, role),
        ).fetchone()
        assert row == (False, False)


def test_existing_rows_get_tsv_after_apply_schema(conn: psycopg.Connection) -> None:
    rebuild_collection(conn, info("t_tsv", 3), DOCS, vectors(DOCS, 3), frozenset())
    conn.execute("ALTER TABLE rag.chunks DROP COLUMN IF EXISTS tsv")
    apply_schema(conn)
    apply_schema(conn)
    counts = searchable_counts(conn)
    assert counts["t_tsv"][0] == counts["t_tsv"][1] > 0
    row = conn.execute(
        "SELECT text FROM rag.chunks WHERE collection = %s "
        "AND tsv @@ plainto_tsquery('english', 'chargers')",
        ("t_tsv",),
    ).fetchone()
    assert row is not None and "charger" in row[0]
