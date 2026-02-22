"""Simple in-memory vector store with pickle persistence.

This lightweight store mimics the minimal interface used by the prototype
(add_documents, query_embedding, persist) so we don't depend on Chroma for
quick experimentation.
"""
import os
import pickle
from typing import List
import numpy as np
from sklearn.metrics.pairwise import cosine_distances
from .config import CHROMA_PERSIST_DIR

_STORE_PATH = os.path.join(CHROMA_PERSIST_DIR, "vector_store.pkl")
_store = None


def _ensure_store_dir():
    os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)


def _load_store():
    global _store
    if _store is not None:
        return _store
    _ensure_store_dir()
    if os.path.exists(_STORE_PATH):
        with open(_STORE_PATH, "rb") as fh:
            _store = pickle.load(fh)
    else:
        _store = {"ids": [], "documents": [], "metadatas": [], "embeddings": []}
    return _store


def add_documents(ids: List[str], documents: List[str], metadatas: List[dict], embeddings: List[List[float]]):
    s = _load_store()
    s["ids"].extend(ids)
    s["documents"].extend(documents)
    s["metadatas"].extend(metadatas)
    s["embeddings"].extend(embeddings)


def persist():
    s = _load_store()
    _ensure_store_dir()
    with open(_STORE_PATH, "wb") as fh:
        pickle.dump(s, fh)


def query_embedding(embedding: List[float], n_results: int = 5):
    s = _load_store()
    if not s["embeddings"]:
        return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
    mat = np.array(s["embeddings"])
    q = np.array(embedding).reshape(1, -1)
    # If dims differ, pad/truncate
    if mat.shape[1] != q.shape[1]:
        # pad smaller to match larger
        maxd = max(mat.shape[1], q.shape[1])
        def _resize(a, d):
            if a.shape[1] < d:
                pad = np.zeros((a.shape[0], d - a.shape[1]))
                return np.concatenate([a, pad], axis=1)
            return a[:, :d]
        mat = _resize(mat, maxd)
        q = _resize(q, maxd)

    dists = cosine_distances(q, mat)[0]
    idx = np.argsort(dists)[:n_results]
    ids = [s["ids"][i] for i in idx]
    docs = [s["documents"][i] for i in idx]
    metas = [s["metadatas"][i] for i in idx]
    distances = [float(dists[i]) for i in idx]
    return {"ids": [ids], "documents": [docs], "metadatas": [metas], "distances": [distances]}
