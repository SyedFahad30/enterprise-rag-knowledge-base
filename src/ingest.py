"""
ingest.py  -  Document Ingestion Pipeline
Fixed version - uses correct Vertex AI SDK datapoint format
"""

import os
import io
import json
import hashlib
import logging
from pathlib import Path
from typing import Iterator

import fitz
import docx
from bs4 import BeautifulSoup
from google.cloud import storage, aiplatform
from google.cloud.aiplatform.matching_engine.matching_engine_index import MatchingEngineIndex
from langchain_google_vertexai import VertexAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
log = logging.getLogger(__name__)

PROJECT_ID    = os.environ["GCP_PROJECT_ID"]
REGION        = os.environ["GCP_REGION"]
BUCKET_NAME   = os.environ["GCP_BUCKET_NAME"]
INDEX_ID      = os.environ["VECTOR_SEARCH_INDEX_ID"]
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE", 512))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 64))

aiplatform.init(project=PROJECT_ID, location=REGION)
gcs_client = storage.Client(project=PROJECT_ID)
bucket     = gcs_client.bucket(BUCKET_NAME)

embedder = VertexAIEmbeddings(
    model_name="text-embedding-004",
    project=PROJECT_ID,
    location=REGION,
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def parse_pdf(data: bytes) -> str:
    doc = fitz.open(stream=data, filetype="pdf")
    pages = []
    for page in doc:
        text = page.get_text("text")
        lines = [l for l in text.split("\n") if len(l.strip()) > 20]
        pages.append("\n".join(lines))
    return "\n\n".join(pages)


def parse_docx(data: bytes) -> str:
    doc = docx.Document(io.BytesIO(data))
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)


def parse_html(data: bytes) -> str:
    soup = BeautifulSoup(data, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)


def parse_txt(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


PARSERS = {
    ".pdf":  parse_pdf,
    ".docx": parse_docx,
    ".html": parse_html,
    ".htm":  parse_html,
    ".txt":  parse_txt,
    ".md":   parse_txt,
}


def load_documents_from_gcs(prefix: str = "docs/") -> Iterator[dict]:
    blobs = list(bucket.list_blobs(prefix=prefix))
    log.info(f"Found {len(blobs)} files in gs://{BUCKET_NAME}/{prefix}")
    for blob in blobs:
        ext = Path(blob.name).suffix.lower()
        if ext not in PARSERS:
            log.warning(f"Skipping unsupported file: {blob.name}")
            continue
        log.info(f"Downloading: {blob.name}")
        raw_bytes = blob.download_as_bytes()
        yield {
            "source":    blob.name,
            "extension": ext,
            "raw_bytes": raw_bytes,
        }


def parse_and_chunk(doc: dict) -> list[dict]:
    parser = PARSERS[doc["extension"]]
    try:
        text = parser(doc["raw_bytes"])
    except Exception as e:
        log.error(f"Parse error for {doc['source']}: {e}")
        return []
    if not text.strip():
        log.warning(f"Empty text extracted from {doc['source']}")
        return []
    raw_chunks = splitter.split_text(text)
    chunks = []
    for i, chunk_text in enumerate(raw_chunks):
        chunk_id = hashlib.md5(f"{doc['source']}::{i}".encode()).hexdigest()
        chunks.append({
            "id":           chunk_id,
            "text":         chunk_text,
            "source":       doc["source"],
            "chunk_index":  i,
            "total_chunks": len(raw_chunks),
        })
    log.info(f"  {doc['source']} -> {len(chunks)} chunks")
    return chunks


def embed_and_upsert(chunks: list[dict], batch_size: int = 100):
    from google.cloud.aiplatform_v1.types import IndexDatapoint
    index = aiplatform.MatchingEngineIndex(INDEX_ID)
    all_datapoints = []
    texts = [c["text"] for c in chunks]
    log.info(f"Embedding {len(texts)} chunks...")
    for i in tqdm(range(0, len(texts), batch_size)):
        batch_texts  = texts[i : i + batch_size]
        batch_chunks = chunks[i : i + batch_size]
        embeddings = embedder.embed_documents(batch_texts)
        for chunk, emb in zip(batch_chunks, embeddings):
            datapoint = IndexDatapoint(
                datapoint_id=chunk["id"],
                feature_vector=emb,
            )
            all_datapoints.append(datapoint)
    log.info(f"Upserting {len(all_datapoints)} vectors to Vector Search...")
    index.upsert_datapoints(datapoints=all_datapoints)
    log.info("Upsert complete")




def save_chunk_lookup(chunks: list[dict]):
    lookup = {c["id"]: {"text": c["text"], "source": c["source"]} for c in chunks}
    lookup_json = json.dumps(lookup)
    blob = bucket.blob("chunk-lookup/chunks.json")
    blob.upload_from_string(lookup_json, content_type="application/json")
    log.info(f"Saved chunk lookup with {len(lookup)} entries to GCS")


def run_ingestion_pipeline(gcs_prefix: str = "docs/"):
    log.info("=" * 60)
    log.info("Starting ingestion pipeline")
    log.info(f"Source: gs://{BUCKET_NAME}/{gcs_prefix}")
    log.info("=" * 60)
    all_chunks = []
    for doc in load_documents_from_gcs(prefix=gcs_prefix):
        chunks = parse_and_chunk(doc)
        all_chunks.extend(chunks)
    log.info(f"Total chunks to embed: {len(all_chunks)}")
    if not all_chunks:
        log.warning("No chunks produced - check your documents folder")
        return
    embed_and_upsert(all_chunks)
    save_chunk_lookup(all_chunks)
    log.info("=" * 60)
    log.info(f"Ingestion complete. {len(all_chunks)} chunks indexed.")
    log.info("=" * 60)


if __name__ == "__main__":
    run_ingestion_pipeline()

