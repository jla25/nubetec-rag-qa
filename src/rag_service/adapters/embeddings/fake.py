"""Deterministic embedder for tests and for running without an API key.

It is a hashed bag of words: each word is mapped to a fixed position of the vector, so texts
that share words get similar vectors. It has no semantic understanding (synonyms do not match),
but retrieval is meaningful enough to test the whole pipeline end to end without network.
"""

import hashlib
import re
from collections.abc import Sequence

from rag_service.adapters.embeddings.vectors import l2_normalize

_WORD = re.compile(r"\w+", re.UNICODE)


class FakeEmbedder:
    """Hashed bag-of-words embedder. Same text, same vector, on every machine."""

    def __init__(self, dimension: int) -> None:
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self._dimension
        for word in _WORD.findall(text.lower()):
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            position = int.from_bytes(digest[:4], "big") % self._dimension
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[position] += sign
        return l2_normalize(vector)
