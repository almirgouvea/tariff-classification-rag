"""A deterministic stand-in for the embedding provider (rule 6: no network in tests).

langchain-core's DeterministicFakeEmbedding needs numpy, which this project does not install.
"""

import hashlib

from langchain_core.embeddings import Embeddings


class HashEmbedding(Embeddings):
    """Each text maps to a fixed vector derived from its sha256."""

    def __init__(self, size: int) -> None:
        self.size = size

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [digest[i % len(digest)] / 255 for i in range(self.size)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
