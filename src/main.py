from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from .ingest import ingest_labeled_examples
from .classifier import classify_batch
from pathlib import Path

app = FastAPI(title="Expense Categorization RAG Prototype")


class Transaction(BaseModel):
    id: str
    date: Optional[str]
    amount: float
    description: str


class ClassifyRequest(BaseModel):
    transactions: List[Transaction]


class ClassifyResponse(BaseModel):
    items: List[dict]
    totals: dict


@app.post("/ingest-sample")
def ingest_sample():
    path = Path(__file__).parent.parent / "sample_data" / "labeled_examples.jsonl"
    if not path.exists():
        raise HTTPException(status_code=404, detail="sample data not found")
    cnt = ingest_labeled_examples(str(path))
    return {"ingested_examples": cnt}


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest):
    txs = [t.dict() for t in req.transactions]
    out = classify_batch(txs)
    return out


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.main:app", host="0.0.0.0", port=8000, reload=True)
