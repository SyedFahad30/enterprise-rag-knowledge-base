# Enterprise RAG Knowledge Base
### GCP FDE Portfolio — Project A

> Production RAG system: Vertex AI Vector Search + Gemini 1.5 Pro + Guardrails AI + LangSmith

---

## Architecture

```
GCS Bucket (raw docs)
       │  Cloud Storage event
       ▼
Ingestion pipeline (Cloud Run job)
  ├── PyMuPDF  (PDF)
  ├── python-docx  (Word)
  └── BeautifulSoup  (HTML)
       │
       ▼  512-token chunks
Vertex AI text-embedding-004
       │  768-dim vectors
       ▼
Vertex AI Vector Search (streaming index)
       │
       ▼  top-10 candidates
BM25 hybrid reranker
       │  top-5 chunks
       ▼
Guardrails (PII + topic)
       │
       ▼
Gemini 1.5 Pro (grounded generation)
       │
       ▼
FastAPI → Cloud Run  ←→  Streamlit UI → Cloud Run
       │
       ▼
LangSmith (full trace observability)
```

---

## Results

| Metric | Value |
|---|---|
| Documents indexed | ___ |
| Total chunks | ___ |
| Avg retrieval confidence | ___ |
| Avg query latency | ___ms |
| PII blocks (last 7 days) | ___ |
| Off-topic blocks (last 7 days) | ___ |

---

## Quickstart

### Prerequisites
- GCP project with billing enabled
- `gcloud` CLI authenticated
- Docker Desktop running
- Python 3.11+
- LangSmith account (free at smith.langchain.com)

### Step 1 — Clone and configure
```bash
git clone https://github.com/YOUR_USERNAME/enterprise-rag-knowledge-base
cd enterprise-rag-knowledge-base
cp .env.example .env
# Edit .env with your values
```

### Step 2 — Upload documents to GCS
```bash
# Put your PDFs/Word docs/HTML files in data/docs/
mkdir -p data/docs
cp /path/to/your/docs/* data/docs/

# Edit setup_gcs.sh with your project ID and bucket name
chmod +x setup_gcs.sh
./setup_gcs.sh
```

### Step 3 — Create Vertex AI Vector Search index
```bash
pip install -r requirements.txt
python src/setup_vector_search.py
# Takes ~45 minutes. Add output IDs to .env
```

### Step 4 — Run ingestion pipeline
```bash
python src/ingest.py
# Processes all docs in GCS, embeds, and indexes to Vector Search
```

### Step 5 — Run locally
```bash
# Terminal 1: API server
cd src && uvicorn main:app --reload --port 8000

# Terminal 2: Streamlit UI
cd src && streamlit run app.py
# Open http://localhost:8501
```

### Step 6 — Deploy to Cloud Run
```bash
chmod +x deploy.sh
# Edit PROJECT_ID and other vars in deploy.sh
./deploy.sh
# Prints public URLs for API and UI
```

---

## Repo Structure

```
enterprise-rag-knowledge-base/
├── README.md
├── requirements.txt
├── .env.example
├── setup_gcs.sh           ← Step 1: GCS setup
├── deploy.sh              ← Step 8: Cloud Run deployment
├── data/
│   └── docs/              ← Put your documents here (gitignored)
├── src/
│   ├── setup_vector_search.py  ← Step 4: Create VS index
│   ├── ingest.py               ← Steps 2-3: Ingestion pipeline
│   ├── retriever.py            ← Steps 4-5: Hybrid RAG chain
│   ├── guardrails.py           ← Step 6: PII + topic guardrails
│   ├── main.py                 ← Step 7: FastAPI backend
│   └── app.py                  ← Step 8: Streamlit UI
├── docker/
│   ├── Dockerfile.api
│   └── Dockerfile.ui
└── tests/
    └── test_rag.py
```

---

## Skills Demonstrated

`Vertex AI Vector Search` `text-embedding-004` `Gemini 1.5 Pro` `Hybrid retrieval (BM25 + dense)` `Guardrails AI` `Presidio PII detection` `LangSmith observability` `FastAPI` `Streamlit` `Cloud Run` `Cloud Storage` `Docker`

---

## Resume Bullet

> "Deployed a production RAG system on GCP for a 500-document enterprise corpus — Vertex AI Vector Search hybrid retrieval (dense + BM25), Gemini 1.5 Pro generation with inline source citation, Guardrails AI for PII blocking and topic enforcement, LangSmith observability dashboard tracking per-query latency and token cost. Deployed via Docker to Cloud Run with public demo URL."

---

## Live Demo

[Add your Cloud Run UI URL here after deployment]

## Related Projects
- [Project B → Multi-tool AI Agent with LangGraph](../rag-langgraph-agent)
- [Project D → Agentic Anomaly Investigation](../agentic-anomaly-pipeline)
