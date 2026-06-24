"""
app.py  —  Step 8 (Streamlit UI)
Chat interface with source citations, confidence meter,
guardrail indicators, and LangSmith trace link.
"""

import os
import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("RAG_API_URL", "http://localhost:8000")

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Enterprise Knowledge Base",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# CUSTOM STYLES
# ─────────────────────────────────────────────────────────────

st.markdown("""
<style>
  .source-card {
    background: #f8f9fa;
    border: 1px solid #e0e0e0;
    border-left: 3px solid #1a73e8;
    border-radius: 6px;
    padding: 8px 12px;
    margin: 4px 0;
    font-size: 13px;
  }
  .blocked-msg {
    background: #fce8e6;
    border: 1px solid #f5c6c3;
    border-left: 3px solid #d93025;
    border-radius: 6px;
    padding: 10px 14px;
    color: #c5221f;
  }
  .confidence-high  { color: #1e8e3e; font-weight: 500; }
  .confidence-med   { color: #f29900; font-weight: 500; }
  .confidence-low   { color: #d93025; font-weight: 500; }
  .metric-label {
    font-size: 11px;
    color: #5f6368;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://cloud.google.com/images/social-icon-google-cloud-1200-630.png", width=120)
    st.markdown("### ⚙️ Settings")

    top_k = st.slider("Sources to retrieve", 1, 10, 5)
    show_scores = st.toggle("Show retrieval scores", value=True)
    show_sources = st.toggle("Show source documents", value=True)

    st.divider()
    st.markdown("### 🏗️ Architecture")
    st.markdown("""
    - **Retrieval:** Vertex AI Vector Search + BM25
    - **Generation:** Gemini 1.5 Pro
    - **Guardrails:** Presidio PII + topic classifier
    - **Observability:** LangSmith
    - **Deployment:** Cloud Run
    """)

    st.divider()
    langsmith_url = os.getenv("LANGSMITH_PROJECT_URL", "#")
    st.markdown(f"[📊 View LangSmith Traces]({langsmith_url})")

    if st.button("🔄 Trigger Ingestion"):
        with st.spinner("Running ingestion pipeline..."):
            try:
                resp = httpx.post(f"{API_URL}/ingest/trigger", timeout=120)
                if resp.status_code == 200:
                    st.success("Ingestion complete!")
                else:
                    st.error(f"Ingestion failed: {resp.status_code}")
            except Exception as e:
                st.error(f"Error: {e}")


# ─────────────────────────────────────────────────────────────
# MAIN UI
# ─────────────────────────────────────────────────────────────

st.markdown("## 💎 Enterprise Knowledge Base")
st.markdown(
    "Ask questions about your organization's internal documents. "
    "Powered by Vertex AI Vector Search + Gemini 1.5 Pro."
)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("refused"):
            st.markdown(
                f'<div class="blocked-msg">🛡️ {msg["content"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(msg["content"])

        # Show sources for assistant messages
        if msg["role"] == "assistant" and show_sources and msg.get("sources"):
            with st.expander(f"📚 Sources ({len(msg['sources'])} documents)", expanded=False):
                for src in msg["sources"]:
                    score_class = (
                        "confidence-high" if src["score"] > 0.75
                        else "confidence-med" if src["score"] > 0.55
                        else "confidence-low"
                    )
                    score_html = (
                        f'<span class="{score_class}">●</span> {src["score"]:.2f}'
                        if show_scores else ""
                    )
                    st.markdown(
                        f'<div class="source-card">'
                        f'📄 <strong>{src["source"]}</strong> {score_html}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

        # Metrics row for assistant messages
        if msg["role"] == "assistant" and msg.get("latency_ms"):
            col1, col2, col3 = st.columns(3)
            with col1:
                conf = msg.get("confidence", 0)
                conf_class = "confidence-high" if conf > 0.75 else "confidence-med" if conf > 0.55 else "confidence-low"
                st.markdown(
                    f'<div class="metric-label">Confidence</div>'
                    f'<div class="{conf_class}">{conf:.0%}</div>',
                    unsafe_allow_html=True,
                )
            with col2:
                st.markdown(
                    f'<div class="metric-label">Latency</div>'
                    f'<div>{msg["latency_ms"]}ms</div>',
                    unsafe_allow_html=True,
                )
            with col3:
                status = "🛡️ Blocked" if msg.get("refused") else "✅ Answered"
                st.markdown(
                    f'<div class="metric-label">Status</div>'
                    f'<div>{status}</div>',
                    unsafe_allow_html=True,
                )


# ─────────────────────────────────────────────────────────────
# QUERY INPUT
# ─────────────────────────────────────────────────────────────

if question := st.chat_input("Ask your knowledge base..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Call API
    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            try:
                resp = httpx.post(
                    f"{API_URL}/query",
                    json={"question": question, "top_k": top_k},
                    timeout=30,
                )
                resp.raise_for_status()
                data = resp.json()

                if data.get("refused"):
                    st.markdown(
                        f'<div class="blocked-msg">🛡️ {data["answer"]}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(data["answer"])

                # Save to session state
                st.session_state.messages.append({
                    "role":           "assistant",
                    "content":        data["answer"],
                    "sources":        data.get("sources", []),
                    "confidence":     data.get("confidence", 0),
                    "refused":        data.get("refused", False),
                    "refusal_reason": data.get("refusal_reason", ""),
                    "latency_ms":     data.get("latency_ms", 0),
                })

            except httpx.RequestError as e:
                st.error(f"Connection error: {e}. Is the API server running?")
            except Exception as e:
                st.error(f"Unexpected error: {e}")

    st.rerun()
