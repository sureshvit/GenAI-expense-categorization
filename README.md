# Credit Card Expense Categorization — Minimal RAG Prototype

Quick prototype: retrieve grounded examples from a document store (Chroma), classify transactions using a similarity-weighted (kNN) classifier, and expose a FastAPI + Streamlit demo. The design is intentionally modular so you can swap in an Ollama LLM + LangChain Graph later.

Features
- Ingest sample labeled examples into Chroma
- Retrieve top-K similar labeled examples for each transaction (RAG) and do similarity-weighted voting
- API endpoint: `/classify` → returns categorized items + totals (JSON)
- Streamlit UI for quick demo

Stack (prototype)
- Vector DB: Chroma
- Embeddings: sentence-transformers (`all-MiniLM-L6-v2`)
- Backend: FastAPI
- UI: Streamlit
- Optional: Ollama (local LLM) can be integrated later

Run (development)
1. Install deps: `pip install -r requirements.txt`
2. Ingest sample data:
   - Start the FastAPI server (step 3) and call `/ingest-sample` or run `python src/ingest.py`.
3. Start API: `uvicorn src.main:app --reload --port 8000`
4. Start UI: `streamlit run src/streamlit_app.py`

Next steps to extend
- Replace k-NN voting with an LLM (Ollama) call that is grounded by retrieved examples (function calling + strict JSON schema)
- Wrap the pipeline as a LangChain Graph for production orchestration
- Add active-learning & human-in-loop labeling UI

Notes
- No external API keys required for this prototype.
- To add Ollama: install and run Ollama locally, then plug in an LLM wrapper in `src/llm_wrapper.py`.
