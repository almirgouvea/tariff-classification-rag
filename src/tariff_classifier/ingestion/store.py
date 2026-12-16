"""The `rag` schema in Postgres + pgvector, and the rebuild of one collection.

A rebuild runs in a single transaction: the old version of the collection stays visible
until the new one is complete and has passed the exclusion check (rule 5). Any failure,
including a dropped connection, rolls back to the previous version.
"""

from collections.abc import Sequence
from datetime import datetime
from importlib.resources import files
from typing import Final

import psycopg
from psycopg import sql
from pydantic import BaseModel, ConfigDict, SecretStr

from tariff_classifier.db import vector_literal as vector_literal
from tariff_classifier.ingestion.corpus import DocumentDraft
from tariff_classifier.ingestion.errors import IngestError


class CollectionInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    chunking: str
    embedding_model: str
    dimensions: int
    built_at: datetime
    inputs_sha256: str


def schema_sql() -> str:
    return files("tariff_classifier.ingestion").joinpath("schema.sql").read_text(encoding="utf-8")


def apply_schema(conn: psycopg.Connection) -> None:
    with conn.transaction():
        conn.execute(schema_sql())


def searchable_counts(conn: psycopg.Connection) -> dict[str, tuple[int, int]]:
    """Per collection: chunks with a full-text vector, and all chunks."""
    rows = conn.execute(
        "SELECT collection, count(tsv), count(*) FROM rag.chunks "
        "GROUP BY collection ORDER BY collection"
    ).fetchall()
    return {str(name): (int(searchable), int(total)) for name, searchable, total in rows}


def rebuild_collection(
    conn: psycopg.Connection,
    info: CollectionInfo,
    documents: Sequence[DocumentDraft],
    vectors: Sequence[Sequence[float]],
    excluded: frozenset[str],
) -> None:
    """Replace the collection `info.name` with `documents`, one vector per chunk, in order."""
    chunk_count = sum(len(document.chunks) for document in documents)
    if len(vectors) != chunk_count:
        raise IngestError(f"{len(vectors)} vectors for {chunk_count} chunks")
    if any(len(vector) != info.dimensions for vector in vectors):
        raise IngestError(f"every vector must have {info.dimensions} values")

    with conn.transaction(), conn.cursor() as cur:
        cur.execute("DELETE FROM rag.collections WHERE name = %s", (info.name,))
        cur.execute(
            "INSERT INTO rag.collections "
            "(name, chunking, embedding_model, dimensions, built_at, inputs_sha256) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (
                info.name,
                info.chunking,
                info.embedding_model,
                info.dimensions,
                info.built_at,
                info.inputs_sha256,
            ),
        )
        cur.executemany(
            "INSERT INTO rag.documents "
            "(collection, source, ref, ruling_date, codes, codes_current, title, url) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            [
                (
                    info.name,
                    document.source,
                    document.ref,
                    document.ruling_date,
                    list(document.codes),
                    document.codes_current,
                    document.title,
                    document.url,
                )
                for document in documents
            ],
            returning=True,
        )
        document_ids: list[int] = []
        while True:
            row = cur.fetchone()
            if row is not None:
                document_ids.append(row[0])
            if not cur.nextset():
                break

        rows = []
        vector_iter = iter(vectors)
        for document_id, document in zip(document_ids, documents, strict=True):
            for chunk in document.chunks:
                rows.append(
                    (
                        document_id,
                        info.name,
                        chunk.section,
                        chunk.position,
                        chunk.text,
                        chunk.tokens,
                        vector_literal(next(vector_iter)),
                    )
                )
        cur.executemany(
            "INSERT INTO rag.chunks "
            "(document_id, collection, section, position, text, tokens, embedding) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s::vector)",
            rows,
        )

        cur.execute(
            "SELECT ref FROM rag.documents "
            "WHERE collection = %s AND source = 'ruling' AND ref = ANY(%s) ORDER BY ref",
            (info.name, sorted(excluded)),
        )
        leaked = [row[0] for row in cur.fetchall()]
        if leaked:
            raise IngestError(f"excluded rulings reached the index: {', '.join(leaked)}")


def collection_counts(conn: psycopg.Connection, name: str) -> dict[str, int]:
    """`documents`, plus the chunk count of each section that has at least one chunk."""
    row = conn.execute(
        "SELECT count(*) FROM rag.documents WHERE collection = %s", (name,)
    ).fetchone()
    counts = {"documents": int(row[0]) if row else 0}
    for section, count in conn.execute(
        "SELECT section, count(*) FROM rag.chunks WHERE collection = %s "
        "GROUP BY section ORDER BY section",
        (name,),
    ):
        counts[str(section)] = int(count)
    return counts


READER_ROLE: Final = "classifier_reader"


def create_reader_role(
    conn: psycopg.Connection, password: SecretStr, role: str = READER_ROLE
) -> int:
    """Create or update the service's read-only role; return the `rag` tables it can read.

    The role can log in, read every table in `rag` (and tables created there later by this
    connection's role), and reach the schema holding pgvector (`extensions` on Supabase,
    `public` in the compose database). Every transaction defaults to read-only and statements
    stop after 5 s. Running it again only resets the password and the grants. Only a SCRAM
    verifier of the password is sent, and nothing is printed.
    """
    name = sql.Identifier(role)
    exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone()
    verb = sql.SQL("ALTER") if exists else sql.SQL("CREATE")
    # A SCRAM verifier, hashed client-side: Postgres logs a failing statement verbatim, and
    # hosted databases may log role DDL, so the plain password never travels in SQL.
    verifier = conn.pgconn.encrypt_password(
        password.get_secret_value().encode(), role.encode(), b"scram-sha-256"
    )
    conn.execute(
        sql.SQL("{} ROLE {} LOGIN PASSWORD {}").format(verb, name, sql.Literal(verifier.decode()))
    )
    conn.execute(sql.SQL("GRANT USAGE ON SCHEMA rag TO {}").format(name))
    conn.execute(sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA rag TO {}").format(name))
    conn.execute(
        sql.SQL("ALTER DEFAULT PRIVILEGES IN SCHEMA rag GRANT SELECT ON TABLES TO {}").format(name)
    )
    found = conn.execute(
        "SELECT n.nspname FROM pg_extension e JOIN pg_namespace n ON n.oid = e.extnamespace "
        "WHERE e.extname = 'vector'"
    ).fetchone()
    if found is None:
        raise IngestError("the vector extension is not installed in this database")
    vector_schema = sql.Identifier(str(found[0]))
    conn.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(vector_schema, name))
    conn.execute(
        sql.SQL('ALTER ROLE {} SET search_path = "$user", public, {}').format(name, vector_schema)
    )
    for setting, value in (
        ("default_transaction_read_only", "on"),
        ("statement_timeout", "5s"),
        ("idle_in_transaction_session_timeout", "10s"),
    ):
        conn.execute(
            sql.SQL("ALTER ROLE {} SET {} = {}").format(
                name, sql.Identifier(setting), sql.Literal(value)
            )
        )
    row = conn.execute(
        "SELECT count(*) FROM information_schema.role_table_grants "
        "WHERE grantee = %s AND table_schema = 'rag' AND privilege_type = 'SELECT'",
        (role,),
    ).fetchone()
    return int(row[0]) if row else 0
