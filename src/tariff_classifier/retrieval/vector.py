"""Vector search over one collection of the index, as a LangChain retriever.

The question is embedded with the collection's own model (as a query), and the nearest
chunks by cosine distance come back as Documents carrying their ruling or HTS line.

The search is exact (`ORDER BY embedding <=> query`), with no vector index: pgvector cannot
index `vector` columns above 2000 dimensions, both models here return 2048, and a few
thousand chunks per collection are scanned in milliseconds with nothing lost to
approximation. A larger index would store `halfvec` (indexable up to 4000 dimensions) or
fewer dimensions.

Questions are user text: they reach SQL only as the embedding, a query parameter. The
connection is read-only for the session, since searching never needs to write.
"""

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from datetime import datetime
from typing import Any, Final, Literal

import psycopg
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import BaseModel, ConfigDict, PrivateAttr

from tariff_classifier.db import vector_literal
from tariff_classifier.retrieval.errors import RetrievalError

Sources = Literal["all", "rulings"]

UNREACHABLE: Final = (
    "database unreachable: check DATABASE_URL and that the Supabase project is not paused"
)

# The chunk and document columns every search returns, before its own score column.
# A connection to search with, used as `with connect() as conn`: a plain read-only connection
# (closed on exit) or a pooled one (returned to the pool on exit).
Connect = Callable[[], AbstractContextManager[psycopg.Connection]]

CHUNK_COLUMNS: Final = (
    "c.id, c.text, c.section, d.source, d.ref, d.codes, d.ruling_date, d.codes_current, d.url"
)

_SEARCH: Final = f"""
SELECT {CHUNK_COLUMNS}, c.embedding <=> %s::vector AS distance
FROM rag.chunks c JOIN rag.documents d ON d.id = c.document_id
WHERE c.collection = %s AND (%s = 'all' OR d.source = 'ruling')
ORDER BY distance, c.id
LIMIT %s
"""


def chunk_document(row: Sequence[Any], score_key: str) -> Document:
    """A Document from the CHUNK_COLUMNS of a row followed by one score column."""
    chunk_id, text, section, source, ref, codes, ruling_date, codes_current, url, score = row
    return Document(
        page_content=text,
        metadata={
            "chunk_id": int(chunk_id),
            "source": source,
            "ref": ref,
            "section": section,
            "codes": list(codes),
            "ruling_date": ruling_date.isoformat() if ruling_date else None,
            "codes_current": bool(codes_current),
            "url": url,
            score_key: float(score),
        },
    )


_RULING: Final = f"""
SELECT {CHUNK_COLUMNS}, 0.0 AS distance
FROM rag.chunks c JOIN rag.documents d ON d.id = c.document_id
WHERE c.collection = %s AND d.source = 'ruling' AND d.ref = %s
ORDER BY c.id
"""

# Every chunk of one ruling, by its number (the agent's get_ruling tool, stage 9).
RulingReader = Callable[[str], list[Document]]


def read_ruling_chunks(conn: psycopg.Connection, collection: str, ref: str) -> list[Document]:
    """The chunks of ruling `ref` in `collection`, in index order; [] for an unknown ref.

    The number comes from a model's tool call, so it reaches SQL only as a parameter.
    """
    rows = conn.execute(_RULING, (collection, ref)).fetchall()
    return [chunk_document(row, "distance") for row in rows]


def ruling_reader(connect: Connect, collection: str) -> RulingReader:
    """Reads one ruling's chunks per call, on a connection from `connect`."""

    def read(ref: str) -> list[Document]:
        with connect() as conn:
            return read_ruling_chunks(conn, collection, ref)

    return read


class StoredCollection(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    chunking: str
    embedding_model: str
    dimensions: int
    built_at: datetime
    inputs_sha256: str


def connect_readonly(url: str) -> psycopg.Connection:
    try:
        conn = psycopg.connect(url, autocommit=True, connect_timeout=10)
    except psycopg.Error:
        # libpq's message can echo part of the URL (rule 7).
        raise RetrievalError(UNREACHABLE) from None
    conn.execute("SET default_transaction_read_only = on")
    return conn


def read_collection(conn: psycopg.Connection, name: str) -> StoredCollection:
    row = conn.execute(
        "SELECT name, chunking, embedding_model, dimensions, built_at, inputs_sha256 "
        "FROM rag.collections WHERE name = %s",
        (name,),
    ).fetchone()
    if row is None:
        raise RetrievalError(f"collection {name} not found: build it first")
    keys = ("name", "chunking", "embedding_model", "dimensions", "built_at", "inputs_sha256")
    return StoredCollection.model_validate(dict(zip(keys, row, strict=True)))


class PgVectorRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    connect: Connect
    collection: str
    embedding_model: str
    embeddings: Embeddings
    k: int = 8
    sources: Sources = "all"

    _info: StoredCollection | None = PrivateAttr(default=None)

    def info(self) -> StoredCollection:
        """The collection as stored, checked against the model given (read once)."""
        if self._info is None:
            with self.connect() as conn:
                stored = read_collection(conn, self.collection)
            if stored.embedding_model != self.embedding_model:
                raise RetrievalError(
                    f"collection {self.collection} was built with {stored.embedding_model}, "
                    f"not {self.embedding_model}"
                )
            self._info = stored
        return self._info

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        info = self.info()
        vector = self.embeddings.embed_query(query)
        if len(vector) != info.dimensions:
            raise RetrievalError(
                f"the query has {len(vector)} dimensions; {self.collection} has {info.dimensions}"
            )
        with self.connect() as conn:
            rows = conn.execute(
                _SEARCH, (vector_literal(vector), self.collection, self.sources, self.k)
            ).fetchall()
        return [chunk_document(row, "distance") for row in rows]
