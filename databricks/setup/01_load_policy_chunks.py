# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Load policy chunks into Delta
# MAGIC
# MAGIC Loads the 212 Aurora Stay policy chunks (exported from the original FAISS index into
# MAGIC `data/policy_chunks.jsonl`) into a Unity Catalog Delta table with Change Data Feed on,
# MAGIC which a Delta Sync Vector Search index needs.
# MAGIC
# MAGIC Run this from the repo cloned as a **Databricks Git folder** so the relative path resolves.
# MAGIC To refresh the policies later, overwrite this table and re-sync the index (notebook 02).

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "aurora_stay")
dbutils.widgets.text("source_path", "../../data/policy_chunks.jsonl")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
source_path = dbutils.widgets.get("source_path")
table = f"{catalog}.{schema}.policy_chunks"

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {table} (
  chunk_id   INT    NOT NULL COMMENT 'Stable id carried over from the FAISS index',
  source     STRING COMMENT 'Source policy document',
  content    STRING COMMENT 'Chunk text that gets embedded and retrieved',
  updated_at TIMESTAMP
)
COMMENT 'Aurora Stay policy chunks used for RAG retrieval'
TBLPROPERTIES (delta.enableChangeDataFeed = true)
""")

# COMMAND ----------

import json, os
import pandas as pd
from pyspark.sql import functions as F

path = os.path.abspath(source_path)
with open(path, encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

pdf = pd.DataFrame(rows)[["chunk_id", "source", "content"]]
pdf["source"] = pdf["source"].str.replace("datasets/", "", regex=False)

df = (spark.createDataFrame(pdf)
      .withColumn("chunk_id", F.col("chunk_id").cast("int"))
      .withColumn("updated_at", F.current_timestamp()))

df.createOrReplaceTempView("new_chunks")

# MERGE keeps chunk_ids stable and only changes rows that actually changed,
# so the Vector Search sync re-embeds as little as possible.
spark.sql(f"""
MERGE INTO {table} t
USING new_chunks s ON t.chunk_id = s.chunk_id
WHEN MATCHED AND (t.content <> s.content OR t.source <> s.source) THEN UPDATE SET *
WHEN NOT MATCHED THEN INSERT *
WHEN NOT MATCHED BY SOURCE THEN DELETE
""")

display(spark.sql(f"SELECT source, count(*) AS chunks FROM {table} GROUP BY source ORDER BY source"))
