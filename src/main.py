"""
main.py  —  Step 7 (FastAPI Backend)
REST API wrapping the full RAG pipeline:
  Input guardrails → RAG retrieval + Gemini → Output guardrails
LangSmith tracing is auto-enabled via LANGCHAIN_TRACING_V2 env var.
"""

import os
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import structlog

from retriever  import retrieve_and_generate, RAGResponse
from guardrails import (
    run_input_guardrails,
    run_output_guardrails,
    GuardrailStatus,
)

# ── Structured logging ────────────────────────────────────────
structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.JSONRenderer(),
    ]
)
log = structlog.get_logger()


# ─────────────────────────────────────────────────────────────
# APP SETUP
# ─────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("enterprise_rag_starting", project=os.environ.get("GCP_PROJECT_ID"))
    yield
    log.info("enterprise_rag_shutting_down")


app = FastAPI(
    title="Enterprise RAG API",
    description="GCP-native RAG with Vertex AI, Gemini, Guardrails, LangSmith",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # Restrict in production to your Cloud Run URLs
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────
# REQUEST / RESPONSE MODELS
# ─────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=1000)
    top_k:    int = Field(default=5, ge=1, le=10)


class SourceInfo(BaseModel):
    source:      str
    score:       float
    dense_score: float
    bm25_score:  float


class QueryResponse(BaseModel):
    answer:      str
    sources:     list[SourceInfo]
    confidence:  float
    refused:     bool
    refusal_reason: str
    latency_ms:  int


class HealthResponse(BaseModel):
    status:  str
    version: str
    project: str


# ─────────────────────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check — used by Cloud Run readiness probe."""
    return HealthResponse(
        status="ok",
        version="1.0.0",
        project=os.environ.get("GCP_PROJECT_ID", "unknown"),
    )


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest, request: Request):
    """
    Main RAG endpoint. Full pipeline:
    1. Input guardrails (PII + topic)
    2. Hybrid retrieval (Vertex AI + BM25)
    3. Gemini generation with citation
    4. Output guardrails (PII scrubbing)
    """
    start_ms = time.time()

    log.info(
        "query_received",
        question_preview=req.question[:60],
        top_k=req.top_k,
        client_ip=request.client.host if request.client else "unknown",
    )

    # ── Step 1: Input guardrails ──────────────────────────────
    guard_result = run_input_guardrails(req.question)

    if guard_result.status == GuardrailStatus.BLOCKED:
        reason = guard_result.reason
        log.info("query_blocked", reason=reason)

        blocked_message = {
            "off_topic": (
                "This question is outside the scope of this knowledge base. "
                "I can only answer questions about cloud computing, GCP, "
                "machine learning, data engineering, and related technical topics."
            ),
        }.get(reason, "This question cannot be processed.")

        return QueryResponse(
            answer=blocked_message,
            sources=[],
            confidence=0.0,
            refused=True,
            refusal_reason=reason,
            latency_ms=int((time.time() - start_ms) * 1000),
        )

    # ── Step 2 & 3: Retrieve + Generate ──────────────────────
    rag_result: RAGResponse = retrieve_and_generate(
        question=guard_result.cleaned_input,
        top_k=req.top_k,
    )

    # ── Step 4: Output guardrails ─────────────────────────────
    clean_answer = run_output_guardrails(rag_result.answer)

    latency_ms = int((time.time() - start_ms) * 1000)

    log.info(
        "query_completed",
        confidence=rag_result.confidence,
        refused=rag_result.refused,
        sources_count=len(rag_result.sources),
        latency_ms=latency_ms,
    )

    return QueryResponse(
        answer=clean_answer,
        sources=[
            SourceInfo(
                source=c.source.split("/")[-1],   # show filename only
                score=c.score,
                dense_score=c.dense_score,
                bm25_score=c.bm25_score,
            )
            for c in rag_result.sources
        ],
        confidence=rag_result.confidence,
        refused=rag_result.refused,
        refusal_reason=rag_result.refusal_reason,
        latency_ms=latency_ms,
    )


@app.post("/ingest/trigger")
async def trigger_ingestion(prefix: str = "docs/"):
    """
    Trigger the ingestion pipeline via API call.
    In production, this would be triggered by Cloud Storage event via Eventarc.
    """
    from ingest import run_ingestion_pipeline
    import asyncio

    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, run_ingestion_pipeline, prefix)
    return {"status": "ingestion_triggered", "prefix": prefix}
