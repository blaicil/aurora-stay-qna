# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · (Optional) Serve the fine-tuned embedding model on Databricks
# MAGIC
# MAGIC The original app embedded with `HarishMaths/Hotel-Policy-Embedding`. To keep that
# MAGIC retrieval quality instead of `databricks-gte-large-en`, register it in Unity Catalog
# MAGIC and serve it, then use the endpoint name as `embedding_endpoint` in notebook 02
# MAGIC (recreate the index if it already exists with another model).
# MAGIC
# MAGIC Run on a cluster with internet access to Hugging Face (ML runtime recommended).

# COMMAND ----------

# MAGIC %pip install -q sentence-transformers mlflow
# MAGIC %restart_python

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "aurora_stay")
dbutils.widgets.text("hf_model", "HarishMaths/Hotel-Policy-Embedding")
dbutils.widgets.text("endpoint_name", "aurora-hotel-policy-embedding")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
hf_model = dbutils.widgets.get("hf_model")
endpoint_name = dbutils.widgets.get("endpoint_name")
uc_model = f"{catalog}.{schema}.hotel_policy_embedding"

# COMMAND ----------

import mlflow
from sentence_transformers import SentenceTransformer

mlflow.set_registry_uri("databricks-uc")
model = SentenceTransformer(hf_model, device="cpu")

with mlflow.start_run(run_name="hotel-policy-embedding"):
    info = mlflow.sentence_transformers.log_model(
        model,
        name="model",
        task="llm/v1/embeddings",   # OpenAI-style embeddings signature Vector Search expects
        registered_model_name=uc_model,
        input_example=["What is the pet fee?"],
    )
version = info.registered_model_version
print(uc_model, "version", version)

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound
from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput

w = WorkspaceClient()
served = [ServedEntityInput(entity_name=uc_model, entity_version=str(version),
                            workload_size="Small", scale_to_zero_enabled=True)]
try:
    w.serving_endpoints.get(endpoint_name)
    w.serving_endpoints.update_config_and_wait(name=endpoint_name, served_entities=served)
except NotFound:
    w.serving_endpoints.create_and_wait(
        name=endpoint_name, config=EndpointCoreConfigInput(served_entities=served)
    )
print("Endpoint ready:", endpoint_name)

# COMMAND ----------

resp = w.serving_endpoints.query(name=endpoint_name, input=["late checkout fee"])
print(len(resp.data[0].embedding), "dimensions")
