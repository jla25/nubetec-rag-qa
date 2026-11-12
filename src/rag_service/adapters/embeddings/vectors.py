"""Vector helpers shared by embedders."""

import math
from collections.abc import Sequence


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Scale a vector to unit length so dot product equals cosine similarity.

    Gemini only returns normalized vectors at full size (3072); reduced sizes such as 768
    must be normalized by the caller.
    """
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return [0.0 for _ in vector]
    return [value / norm for value in vector]
