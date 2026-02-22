from typing import List
import os

# Categories (closed vocabulary)
CATEGORIES: List[str] = [
    "groceries",
    "dining",
    "travel",
    "transport",
    "utilities",
    "subscription",
    "entertainment",
    "healthcare",
    "other",
]

# Embedding model for prototype (sentence-transformers)
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")

# Chroma persistence directory
CHROMA_PERSIST_DIR = os.environ.get("CHROMA_PERSIST_DIR", "./chroma_db")

# Retriever defaults
TOP_K = 5

# Ollama / local LLM settings (optional)
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
USE_OLLAMA = os.environ.get("USE_OLLAMA", "false").lower() in ("1","true","yes")
