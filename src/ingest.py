import json
from pathlib import Path
from .embeddings import embed_texts
from .store import add_documents, persist


def ingest_labeled_examples(path: str | Path):
    path = Path(path)
    ids = []
    docs = []
    metas = []
    texts = []
    with path.open("r", encoding="utf8") as fh:
        for line in fh:
            obj = json.loads(line)
            ids.append(obj.get("id"))
            texts.append(obj.get("text"))
            docs.append(obj.get("text"))
            metas.append({"category": obj.get("category"), "source_id": obj.get("id")})

    embeddings = embed_texts(texts)
    add_documents(ids=ids, documents=docs, metadatas=metas, embeddings=embeddings)
    persist()
    return len(ids)


if __name__ == "__main__":
    # Resolve sample data path relative to repository root so module runs from any CWD
    default_path = Path(__file__).resolve().parent.parent / "sample_data" / "labeled_examples.jsonl"
    cnt = ingest_labeled_examples(default_path)
    print(f"Ingested {cnt} labeled examples into Chroma.")
