"""Hybrid search: vector and full-text rankings fused by Reciprocal Rank Fusion (RRF).

Each chunk scores sum(1 / (RRF_K + position)) over the rankings it appears in, positions
counted from 1. RRF uses positions only, so cosine distances and `ts_rank_cd` values never
need to be put on one scale, and there is no weight to tune. RRF_K = 60 is the value of the
original paper (Cormack, Clarke and Büttcher, SIGIR 2009) and the default of most
implementations; it is fixed here, not tuned on dev. Ties go to the chunk ranked higher by
the first ranking (the vector search), then to the lower chunk id, so results are stable.
"""

import math
from collections.abc import Sequence
from typing import Final

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

RRF_K: Final = 60
FUSION_DEPTH: Final = 50  # candidates each search hands to the fusion


def rrf_fuse(rankings: Sequence[Sequence[Document]], k: int = RRF_K) -> list[Document]:
    """One ranking from several, by chunk id; a chunk keeps the metadata of its first list."""
    scores: dict[int, float] = {}
    first: dict[int, Document] = {}
    lead: dict[int, int] = {}
    for index, ranking in enumerate(rankings):
        for position, document in enumerate(ranking, start=1):
            chunk_id = int(document.metadata["chunk_id"])
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (k + position)
            first.setdefault(chunk_id, document)
            if index == 0:
                lead.setdefault(chunk_id, position)
    order = sorted(scores, key=lambda c: (-scores[c], lead.get(c, math.inf), c))
    return [
        Document(
            page_content=first[c].page_content,
            metadata={**first[c].metadata, "rrf_score": scores[c]},
        )
        for c in order
    ]


class HybridRetriever(BaseRetriever):
    vector: BaseRetriever
    fulltext: BaseRetriever
    k: int

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        callbacks = run_manager.get_child()
        by_vector = self.vector.invoke(query, config={"callbacks": callbacks})
        by_text = self.fulltext.invoke(query, config={"callbacks": callbacks})
        return rrf_fuse([by_vector, by_text])[: self.k]
