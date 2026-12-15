"""The `rag` schema in Postgres + pgvector, and the rebuild of one collection.

A rebuild runs in a single transaction: the old version of the collection stays visible
until the new one is complete and has passed the exclusion check (rule 5). Any failure,
including a dropped connection, rolls back to the previous version.
"""

from collections.abc import Sequence
from datetime import datetime
from importlib.resources import files

import psycopg
from pydantic import BaseModel, ConfigDict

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


def vector_literal(values: Sequence[float]) -> str:
    """pgvector's text form. Nine significant digits round-trip a float32 exactly."""
    return "[" + ",".join(format(value, ".9g") for value in values) + "]"


def schema_sql() -> str:
    return files("tariff_classifier.ingestion").joinpath("schema.sql").read_text(encoding="utf-8")


def apply_schema(conn: psycopg.Connection) -> None:
    with conn.transaction():
        conn.execute(schema_sql())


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
