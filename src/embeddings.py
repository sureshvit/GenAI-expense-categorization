"""Lightweight embeddings abstraction.

This module prefers a transformer embedder when available, but falls back
to a scikit-learn TF-IDF vectorizer to avoid heavy torch imports during
quick prototypes and CI runs.
"""
from typing import List
from .config import EMBEDDING_MODEL_NAME

_vectorizer = None
_use_transformer = False
_transformer = None


def _init_transformer():
    global _transformer, _use_transformer
    try:
        from sentence_transformers import SentenceTransformer
    except Exception:
        _use_transformer = False
        return
    _transformer = SentenceTransformer(EMBEDDING_MODEL_NAME)
    _use_transformer = True


def embed_text(text: str) -> List[float]:
    """Embed a single text. If transformer is available use it, otherwise use TF-IDF.

    TF-IDF vectorizer will be fit on first call to embed_texts / embed_text when
    no transformer is available.
    """
    vecs = embed_texts([text])
    return vecs[0]


def embed_texts(texts: List[str]) -> List[List[float]]:
    global _vectorizer
    # Try to lazily initialize transformer if possible
    if _transformer is None and not _use_transformer:
        _init_transformer()

    if _use_transformer and _transformer is not None:
        vecs = _transformer.encode(texts)
        return [v.tolist() for v in vecs]

    # Fallback: use TF-IDF (small, fixed-size dense vectors)
    from sklearn.feature_extraction.text import TfidfVectorizer
    if _vectorizer is None:
        _vectorizer = TfidfVectorizer(max_features=512, ngram_range=(1, 2))
        _vectorizer.fit(texts)
        mat = _vectorizer.transform(texts).toarray()
        return [list(r) for r in mat]
    else:
        mat = _vectorizer.transform(texts).toarray()
        return [list(r) for r in mat]
