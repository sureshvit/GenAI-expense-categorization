import streamlit as st
import pandas as pd
import requests
import json
import os

# Determine API URL in this order: ENV -> Streamlit secrets (if available) -> default
API_URL = os.environ.get("API_URL")
if not API_URL:
    try:
        API_URL = st.secrets.get("api_url", None)
    except Exception:
        API_URL = None
if not API_URL:
    API_URL = "http://localhost:8000"

st.title("Credit Card Expense Categorization — RAG Prototype")
st.markdown("Upload a CSV of transactions or paste rows; the app will call the backend `/classify` endpoint.")

# Helper: render classification API response (table + totals + bar chart)

def render_classification(out: dict):
    items_df = pd.DataFrame(out.get("items", []))
    if not items_df.empty:
        display_cols = [c for c in ["id", "date", "description", "amount", "category", "confidence"] if c in items_df.columns]
        st.subheader("Classified transactions")
        st.dataframe(items_df[display_cols])

    totals = out.get("totals", {})
    if totals:
        totals_df = pd.DataFrame.from_dict(totals, orient="index", columns=["total"]) \
            .reset_index().rename(columns={"index": "category"})
        totals_df = totals_df.sort_values("total", ascending=False)
        total_expense = totals_df["total"].sum()
        st.metric("Total expense", f"${total_expense:,.2f}")
        st.subheader("Expenses by category")
        st.bar_chart(totals_df.set_index("category")["total"])
        st.table(totals_df)

uploaded = st.file_uploader("Upload transactions CSV", type=["csv"])

if uploaded is not None:
    df = pd.read_csv(uploaded)
    st.dataframe(df)
    if st.button("Classify uploaded transactions"):
        transactions = []
        for _, r in df.iterrows():
            transactions.append({
                "id": str(r.get("id")),
                "date": r.get("date"),
                "amount": float(r.get("amount")),
                "description": r.get("description"),
            })
        resp = requests.post(f"{API_URL}/classify", json={"transactions": transactions})
        if resp.status_code != 200:
            st.error(f"API error: {resp.status_code} — {resp.text}")
        else:
            render_classification(resp.json())

st.header("Quick sample run")
if st.button("Run sample transactions"):
    sample = [
        {"id":"tx1","date":"2026-02-01","amount":-54.23,"description":"STARBUCKS 455 MAIN ST"},
        {"id":"tx2","date":"2026-02-02","amount":-124.00,"description":"SUPERMARKET CHAIN #842"},
        {"id":"tx3","date":"2026-02-03","amount":-330.00,"description":"DELTA AIRLINES TICKET"},
    ]
    resp = requests.post(f"{API_URL}/classify", json={"transactions": sample})
    if resp.status_code != 200:
        st.error(f"API error: {resp.status_code} — {resp.text}")
    else:
        render_classification(resp.json())

st.markdown("---")
st.markdown("**Notes:** This prototype uses a similarity-weighted kNN on examples stored in Chroma. To switch to an LLM-grounded classifier (Ollama) and LangChain Graph orchestration, see the README.")
