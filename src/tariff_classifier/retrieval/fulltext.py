"""Full-text search over one collection of the index, as a LangChain retriever.

Chunks carry a generated `tsvector` (english configuration: stemmed, no stopwords). The
question goes through `plainto_tsquery`, which ignores any query syntax typed by the user,
and its terms are then joined by OR instead of AND: a product description has 10 to 40
words, and almost no chunk contains all of them, so AND would return nothing. Chunks are
ranked by `ts_rank_cd` (how many terms appear, and how close together).

The question is user text: it reaches SQL only as a query parameter. Lexemes come out of
`plainto_tsquery` already quoted, so swapping ' & ' for ' | ' in its text form cannot inject
operators; hyphenated words keep their valid `<->` phrase. The connection is read-only.
"""

from collections.abc import Callable
from typing import Final

import psycopg
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from tariff_classifier.retrieval.vector import CHUNK_COLUMNS, Sources, chunk_document

_SEARCH: Final = f"""
WITH q AS (SELECT replace(plainto_tsquery('english', %s)::text, ' & ', ' | ')::tsquery AS query)
SELECT {CHUNK_COLUMNS}, ts_rank_cd(c.tsv, q.query) AS text_rank
FROM rag.chunks c JOIN rag.documents d ON d.id = c.document_id, q
WHERE c.collection = %s AND (%s = 'all' OR d.source = 'ruling') AND c.tsv @@ q.query
ORDER BY text_rank DESC, c.id
LIMIT %s
"""


class PgFullTextRetriever(BaseRetriever):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    connect: Callable[[], psycopg.Connection]
    collection: str
    k: int = 8
    sources: Sources = "all"

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        with self.connect() as conn:
            rows = conn.execute(_SEARCH, (query, self.collection, self.sources, self.k)).fetchall()
        return [chunk_document(row, "text_rank") for row in rows]
