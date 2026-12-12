# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Chat logging tables, MLflow experiment and app permissions
# MAGIC
# MAGIC * `chat_logs` — one row per question: answer, retrieved chunks, parameters, latency,
# MAGIC   token usage, status/error, user, session, and the MLflow trace id to jump to the trace.
# MAGIC * `chat_feedback` — thumbs up/down from the app, joined to `chat_logs` on `log_id`.
# MAGIC * `chat_logs_enriched` — view joining both, handy for a dashboard.
# MAGIC * MLflow experiment that stores the traces.
# MAGIC * Grants for the app's service principal.

# COMMAND ----------

dbutils.widgets.text("catalog", "main")
dbutils.widgets.text("schema", "aurora_stay")
dbutils.widgets.text("experiment", "/Shared/aurora-stay-rag")
dbutils.widgets.text("app_service_principal", "", "App service principal (application id)")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
experiment = dbutils.widgets.get("experiment")
app_sp = dbutils.widgets.get("app_service_principal").strip()
fq = f"{catalog}.{schema}"

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {fq}")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {fq}.chat_logs (
  log_id            STRING NOT NULL,
  event_ts          TIMESTAMP,
  session_id        STRING,
  user_email        STRING,
  query             STRING,
  answer            STRING,
  status            STRING COMMENT 'success | error',
  error_message     STRING,
  retrieved_chunks  ARRAY<STRUCT<chunk_id: INT, source: STRING, content: STRING, score: DOUBLE>>,
  k                 INT,
  llm_endpoint      STRING,
  vs_index          STRING,
  temperature       DOUBLE,
  top_p             DOUBLE,
  max_tokens        INT,
  retrieval_ms      INT,
  generation_ms     INT,
  total_ms          INT,
  prompt_tokens     INT,
  completion_tokens INT,
  mlflow_trace_id   STRING,
  app_version       STRING
)
CLUSTER BY (event_ts)
COMMENT 'Aurora Stay RAG app: every question and answer'
""")

spark.sql(f"""
CREATE TABLE IF NOT EXISTS {fq}.chat_feedback (
  log_id     STRING NOT NULL,
  event_ts   TIMESTAMP,
  session_id STRING,
  user_email STRING,
  rating     INT COMMENT '1 = thumbs up, 0 = thumbs down',
  comment    STRING
)
COMMENT 'Aurora Stay RAG app: user feedback on answers'
""")

# Latest feedback per answer, joined to the log.
spark.sql(f"""
CREATE OR REPLACE VIEW {fq}.chat_logs_enriched AS
WITH latest_feedback AS (
  SELECT log_id, rating, comment, event_ts AS feedback_ts
  FROM {fq}.chat_feedback
  QUALIFY row_number() OVER (PARTITION BY log_id ORDER BY event_ts DESC) = 1
)
SELECT l.*,
       CAST(l.event_ts AS DATE)                  AS event_date,
       size(l.retrieved_chunks)                  AS n_chunks,
       transform(l.retrieved_chunks, c -> c.source) AS chunk_sources,
       l.answer LIKE 'The available policy documents do not contain enough information%' AS unanswered,
       f.rating, f.comment AS feedback_comment, f.feedback_ts
FROM {fq}.chat_logs l
LEFT JOIN latest_feedback f USING (log_id)
""")

# COMMAND ----------

# ---- MLflow experiment for traces
import mlflow
mlflow.set_tracking_uri("databricks")
exp = mlflow.set_experiment(experiment)
print("Experiment:", exp.name, exp.experiment_id)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Permissions for the app's service principal
# MAGIC Find the application id on the app's **Authorization** tab after creating the app,
# MAGIC put it in the widget, and re-run this cell. Also give the service principal
# MAGIC **CAN EDIT** on the MLflow experiment (Experiment → Permissions) so it can write traces.

# COMMAND ----------

if app_sp:
    for stmt in [
        f"GRANT USE CATALOG ON CATALOG {catalog} TO `{app_sp}`",
        f"GRANT USE SCHEMA ON SCHEMA {fq} TO `{app_sp}`",
        f"GRANT SELECT ON TABLE {fq}.policy_chunks_index TO `{app_sp}`",
        f"GRANT SELECT, MODIFY ON TABLE {fq}.chat_logs TO `{app_sp}`",
        f"GRANT SELECT, MODIFY ON TABLE {fq}.chat_feedback TO `{app_sp}`",
    ]:
        print(stmt); spark.sql(stmt)

    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.ml import ExperimentAccessControlRequest, ExperimentPermissionLevel
    WorkspaceClient().experiments.update_permissions(
        experiment_id=exp.experiment_id,
        access_control_list=[ExperimentAccessControlRequest(
            service_principal_name=app_sp, permission_level=ExperimentPermissionLevel.CAN_EDIT)],
    )
    print("Granted CAN_EDIT on experiment")
else:
    print("Set the app_service_principal widget to grant permissions.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Handy queries

# COMMAND ----------

display(spark.sql(f"""
SELECT event_date,
       count(*)                                         AS questions,
       count_if(status = 'error')                       AS errors,
       count_if(unanswered)                             AS unanswered,
       round(avg(total_ms))                             AS avg_ms,
       round(percentile(total_ms, 0.95))                AS p95_ms,
       count_if(rating = 1)                             AS thumbs_up,
       count_if(rating = 0)                             AS thumbs_down
FROM {fq}.chat_logs_enriched
GROUP BY event_date ORDER BY event_date DESC
"""))
