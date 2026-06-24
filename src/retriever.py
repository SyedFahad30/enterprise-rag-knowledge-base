"""
retriever.py - Hybrid retrieval and Gemini generation
Loads chunk text from GCS lookup file
"""

import os
import json
import logging
from dataclasses import dataclass, field

from google.cloud import aiplatform, storage
from langchain_google_vertexai import VertexAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger(__name__)

PROJECT_ID    = os.environ["GCP_PROJECT_ID"]
REGION        = os.environ["GCP_REGION"]
ENDPOINT_ID   = os.environ["VECTOR_SEARCH_ENDPOINT_ID"]
BUCKET_NAME   = os.environ["GCP_BUCKET_NAME"]
GOOGLE_AI_KEY = os.environ["GOOGLE_AI_API_KEY"]
TOP_K         = int(os.getenv("TOP_K_RETRIEVAL", 5))

aiplatform.init(project=PROJECT_ID, location=REGION)
gcs_client = storage.Client(project=PROJECT_ID)

embedder = VertexAIEmbeddings(
    model_name="text-embedding-004",
    project=PROJECT_ID,
    location=REGION,
)

gemini = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=GOOGLE_AI_KEY,
    temperature=0.1,
    max_output_tokens=int(os.getenv("MAX_TOKENS_RESPONSE", 1024)),
)

_chunk_lookup = {}

def load_chunk_lookup():
    global _chunk_lookup
    try:
        bucket = gcs_client.bucket(BUCKET_NAME)
        blob   = bucket.blob("chunk-lookup/chunks.json")
        data   = blob.download_as_text()
        _chunk_lookup = json.loads(data)
        log.info(f"Loaded chunk lookup with {len(_chunk_lookup)} entries")
        print(f"CHUNK LOOKUP LOADED: {len(_chunk_lookup)} entries")
    except Exception as e:
        log.warning(f"Could not load chunk lookup: {e}")
        print(f"CHUNK LOOKUP FAILED: {e}")
        _chunk_lookup = {}

load_chunk_lookup()


@dataclass
class RetrievedChunk:
    chunk_id:    str
    text:        str
    source:      str
    score:       float
    dense_score: float
    bm25_score:  float


@dataclass
class RAGResponse:
    answer:         str
    sources:        list = field(default_factory=list)
    confidence:     float = 0.0
    refused:        bool = False
    refusal_reason: str = ""


def dense_retrieve(query: str, top_k: int = 10) -> list:
    try:
        endpoint  = aiplatform.MatchingEngineIndexEndpoint(ENDPOINT_ID)
        query_emb = embedder.embed_query(query)
        response  = endpoint.find_neighbors(
            deployed_index_id="rag_index_deployed",
            queries=[query_emb],
            num_neighbors=top_k,
        )
        results = []
        for neighbor in response[0]:
            chunk_data = _chunk_lookup.get(neighbor.id, {})
            results.append({
                "id":          neighbor.id,
                "text":        chunk_data.get("text", ""),
                "source":      chunk_data.get("source", "unknown"),
                "dense_score": max(0, 1 - neighbor.distance),
            })
        return results
    except Exception as e:
        log.error(f"Dense retrieval error: {e}")
        return []


def bm25_score(query: str, candidates: list) -> list:
    if not candidates:
        return candidates
    tokenized = [c.get("text", "placeholder").lower().split() or ["placeholder"] for c in candidates]
    bm25   = BM25Okapi(tokenized)
    scores = bm25.get_scores(query.lower().split())
    max_s  = max(scores) if max(scores) > 0 else 1.0
    for i, c in enumerate(candidates):
        c["bm25_score"] = float(scores[i]) / max_s
    return candidates


def hybrid_rerank(candidates: list, top_k: int = TOP_K) -> list:
    for c in candidates:
        c["final_score"] = 0.7 * c.get("dense_score", 0) + 0.3 * c.get("bm25_score", 0)
    ranked = sorted(candidates, key=lambda x: x["final_score"], reverse=True)
    return [
        RetrievedChunk(
            chunk_id    = c["id"],
            text        = c.get("text", ""),
            source      = c.get("source", "unknown"),
            score       = round(c["final_score"], 4),
            dense_score = round(c.get("dense_score", 0), 4),
            bm25_score  = round(c.get("bm25_score", 0), 4),
        )
        for c in ranked[:top_k]
    ]


SYSTEM_PROMPT = """You are an Ericsson RAN expert knowledge base assistant.
Answer questions based on the Ericsson documentation context provided.
Rules:
1. Be precise and technical in your answers.
2. Cite sources using [Source: filename] after each claim.
3. If context is insufficient say so clearly.
4. Never fabricate information not in the context.
"""

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", """Context from Ericsson documentation:
---
{context}
---
Question: {question}
Answer:"""),
])


def format_context(chunks: list) -> str:
    if not chunks:
        return "No relevant context found."
    parts = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk.source.split("/")[-1] if chunk.source else "unknown"
        text   = chunk.text if chunk.text else "[No text available]"
        parts.append(f"[{i}] Source: {source}\n{text}")
    return "\n\n".join(parts)


def retrieve_and_generate(question: str, top_k: int = TOP_K) -> RAGResponse:
    log.info(f"RAG query: {question[:80]}...")

    candidates = dense_retrieve(question, top_k=top_k * 2)

    if not candidates:
        return RAGResponse(
            answer="No documents indexed yet. Please run the ingestion pipeline first.",
            refused=True,
            refusal_reason="no_index",
        )

    candidates = bm25_score(question, candidates)
    top_chunks = hybrid_rerank(candidates, top_k=top_k)
    avg_conf   = sum(c.score for c in top_chunks) / len(top_chunks) if top_chunks else 0

    context = format_context(top_chunks)
    chain   = QA_PROMPT | gemini
    result  = chain.invoke({"context": context, "question": question})

    return RAGResponse(
        answer=result.content,
        sources=top_chunks,
        confidence=avg_conf,
    )
