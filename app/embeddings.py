from functools import lru_cache
import numpy as np
from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer("all-MiniLM-L6-v2")  # outputs 384 numbers per text


def embed_many(texts: list[str]) -> np.ndarray:
    return _model().encode(texts, normalize_embeddings=True)


def embed_one(text: str) -> np.ndarray:
    return embed_many([text])[0]
