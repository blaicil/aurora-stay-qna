# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Create the Vector Search endpoint and index
# MAGIC
# MAGIC Creates a **Delta Sync** index on `policy_chunks` with **managed embeddings**:
# MAGIC Databricks embeds the `content` column with the embedding endpoint you choose and
# MAGIC re-embeds changed rows on each sync. No FAISS file to ship with the app anymore.
# MAGIC
# MAGIC Embedding model options:
# MAGIC * `databricks-gte-large-en` (default, pay-per-token Foundation Model API)
# MAGIC * your fine-tuned `HarishMaths/Hotel-Policy-Embedding`, served from Databricks
# MAGIC   with notebook `04_optional_serve_custom_embedding` — put its endpoint name in the widget.

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "aurora_stay")
dbutils.widgets.text("vs_endpoint", "aurora-stay-vs")
dbutils.widgets.text("embedding_endpoint", "databricks-gte-large-en")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
vs_endpoint = dbutils.widgets.get("vs_endpoint")
embedding_endpoint = dbutils.widgets.get("embedding_endpoint")

source_table = f"{catalog}.{schema}.policy_chunks"
index_name = f"{catalog}.{schema}.policy_chunks_index"

# COMMAND ----------

import time
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound
from databricks.sdk.service.vectorsearch import (
    DeltaSyncVectorIndexSpecRequest, EmbeddingSourceColumn, EndpointType,
    PipelineType, VectorIndexType,
)

w = WorkspaceClient()

# ---- Endpoint (compute that serves the index)
try:
    w.vector_search_endpoints.get_endpoint(vs_endpoint)
    print(f"Endpoint {vs_endpoint} already exists")
except NotFound:
    print(f"Creating endpoint {vs_endpoint} (takes a few minutes)…")
    w.vector_search_endpoints.create_endpoint_and_wait(
        name=vs_endpoint, endpoint_type=EndpointType.STANDARD
    )

# COMMAND ----------

# ---- Index
try:
    w.vector_search_indexes.get_index(index_name)
    print(f"Index {index_name} exists, triggering a sync")
    w.vector_search_indexes.sync_index(index_name)
except NotFound:
    print(f"Creating index {index_name}")
    w.vector_search_indexes.create_index(
        name=index_name,
        endpoint_name=vs_endpoint,
        primary_key="chunk_id",
        index_type=VectorIndexType.DELTA_SYNC,
        delta_sync_index_spec=DeltaSyncVectorIndexSpecRequest(
            source_table=source_table,
            pipeline_type=PipelineType.TRIGGERED,  # sync on demand; policies rarely change
            embedding_source_columns=[
                EmbeddingSourceColumn(name="content", embedding_model_endpoint_name=embedding_endpoint)
            ],
            columns_to_sync=["chunk_id", "source", "content"],
        ),
    )

# COMMAND ----------

# ---- Wait until the index is ready, then run a test query
for _ in range(60):
    status = w.vector_search_indexes.get_index(index_name).status
    print(status.detailed_state if status else "unknown", "| indexed rows:",
          status.indexed_row_count if status else None)
    if status and status.ready:
        break
    time.sleep(30)

resp = w.vector_search_indexes.query_index(
    index_name=index_name,
    columns=["chunk_id", "source", "content"],
    query_text="What is the pet fee?",
    num_results=3,
    query_type="HYBRID",
)
for row in resp.result.data_array:
    print(row[:2], "score", row[-1])
    print("   ", row[2][:160].replace("\n", " "), "\n")
