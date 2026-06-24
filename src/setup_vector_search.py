"""
setup_vector_search.py  —  Step 4 pre-requisite
Creates Vertex AI Vector Search index and endpoint.
Run this ONCE before the ingestion pipeline.
Takes ~30–45 minutes for the index to become deployable.
"""

import os
import time
from google.cloud import aiplatform
from dotenv import load_dotenv

load_dotenv()

PROJECT_ID = os.environ["GCP_PROJECT_ID"]
REGION     = os.environ["GCP_REGION"]
BUCKET     = os.environ["GCP_BUCKET_NAME"]

aiplatform.init(project=PROJECT_ID, location=REGION)

print("=" * 60)
print("Setting up Vertex AI Vector Search")
print(f"Project: {PROJECT_ID} | Region: {REGION}")
print("=" * 60)

# ── Step 1: Create the index ──────────────────────────────────
print("\n[1/3] Creating Vector Search index...")
print("  This takes 30–45 minutes. Go make coffee ☕")

index = aiplatform.MatchingEngineIndex.create_tree_ah_index(
    display_name="rag-knowledge-base-index",
    contents_delta_uri=f"gs://{BUCKET}/index-staging/",   # temp GCS path
    dimensions=768,                    # text-embedding-004 output dims
    approximate_neighbors_count=150,
    distance_measure_type="DOT_PRODUCT_DISTANCE",
    index_update_method="STREAM_UPDATE",   # enables real-time updates
    leaf_node_embedding_count=500,
    leaf_nodes_to_search_percent=7,
)

print(f"  ✓ Index created: {index.resource_name}")
print(f"  Index ID: {index.name}")

# ── Step 2: Create the index endpoint ────────────────────────
print("\n[2/3] Creating index endpoint...")

endpoint = aiplatform.MatchingEngineIndexEndpoint.create(
    display_name="rag-knowledge-base-endpoint",
    public_endpoint_enabled=True,       # Accessible from Cloud Run
)

print(f"  ✓ Endpoint created: {endpoint.resource_name}")
print(f"  Endpoint ID: {endpoint.name}")

# ── Step 3: Deploy index to endpoint ─────────────────────────
print("\n[3/3] Deploying index to endpoint...")
print("  This takes another 15–20 minutes...")

deployed = endpoint.deploy_index(
    index=index,
    deployed_index_id="rag_index_deployed",
    display_name="rag-index-deployed",
    machine_type="n1-standard-16",      # Cost-effective for dev/test
    min_replica_count=1,
    max_replica_count=2,
)

print(f"  ✓ Index deployed!")

# ── Print env vars to add to .env ────────────────────────────
print("\n" + "=" * 60)
print("Add these to your .env file:")
print("=" * 60)
print(f"VECTOR_SEARCH_INDEX_ID={index.name}")
print(f"VECTOR_SEARCH_ENDPOINT_ID={endpoint.name}")
print("=" * 60)
