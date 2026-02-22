#Uvicorn running on http://127.0.0.1:8000
#Press CTRL+C to quit
from typing import List, Dict, Any
from .embeddings import embed_text
from .store import query_embedding
from .config import TOP_K, CATEGORIES


def _score_from_dist(distance: float) -> float:
    # convert chroma distance -> positive weight; smaller distance -> larger weight
    return 1.0 / (1.0 + float(distance))


def classify_single(text: str, top_k: int = TOP_K) -> Dict[str, Any]:
    emb = embed_text(text)
    res = query_embedding(emb, n_results=top_k)
    # res structure: keys ids, documents, metadatas, distances
    metadatas = res.get("metadatas", [[]])[0]
    distances = res.get("distances", [[]])[0]
    ids = res.get("ids", [[]])[0]

    scores = {c: 0.0 for c in CATEGORIES}
    sources = []
    for md, dist, sid in zip(metadatas, distances, ids):
        cat = md.get("category", "other")
        w = _score_from_dist(dist)
        scores[cat] = scores.get(cat, 0.0) + w
        sources.append({"source_id": md.get("source_id"), "doc": md.get("category"), "distance": dist, "weight": w, "id": sid})

    # choose best category; if no matches, return other
    total_score = sum(scores.values())
    if total_score == 0:
        best = "other"
        confidence = 0.0
    else:
        best = max(scores.items(), key=lambda x: x[1])[0]
        confidence = scores[best] / total_score

    return {"category": best, "confidence": float(confidence), "scores": scores, "sources": sources}


def classify_batch(transactions: List[Dict[str, Any]]) -> Dict[str, Any]:
    items = []
    totals = {}
    for tx in transactions:
        text = tx.get("description") or tx.get("merchant") or ""
        result = classify_single(text)
        amount = tx.get("amount", 0.0)
        # normalize amount to positive totals
        amt = abs(float(amount)) if amount is not None else 0.0
        cat = result["category"]
        totals[cat] = totals.get(cat, 0.0) + amt
        items.append({
            "id": tx.get("id"),
            "description": text,
            "amount": amount,
            "category": cat,
            "confidence": result["confidence"],
            "sources": result["sources"],
        })

    return {"items": items, "totals": totals}
