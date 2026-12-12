# Aurora Stay RAG on Databricks

The policy Q&A assistant runs entirely on Databricks: Vector Search for retrieval, Model Serving for answers, a Databricks App for the UI, and every question and answer logged to Delta tables and MLflow traces.

```
             ┌──────────────────── Databricks App (Streamlit) ────────────────────┐
 user ─────► │ question ─► Vector Search (HYBRID) ─► LLM serving endpoint ─► answer │
             └──────┬───────────────────────────────────────────────┬────────────┘
                    │ MLflow trace (retrieval + LLM spans)          │ background INSERT via SQL warehouse
                    ▼                                               ▼
        /Shared/aurora-stay-rag experiment          main.aurora_stay.chat_logs / chat_feedback (Delta)

 data/policy_chunks.jsonl ─► main.aurora_stay.policy_chunks (Delta, CDF) ─► policy_chunks_index (Delta Sync, managed embeddings)
```

## What's where

| Path | What it is |
|---|---|
| `data/policy_chunks.jsonl` | The 212 policy chunks exported from the old FAISS index (`backend/faiss_index/index.pkl`) |
| `databricks/setup/01_load_policy_chunks.py` | Loads the chunks into a Delta table (MERGE on `chunk_id`, Change Data Feed on) |
| `databricks/setup/02_create_vector_search_index.py` | Creates the Vector Search endpoint and Delta Sync index, then runs a test query |
| `databricks/setup/03_create_chat_log_tables.py` | Creates `chat_logs`, `chat_feedback`, the `chat_logs_enriched` view and the MLflow experiment, and grants the app's service principal access |
| `databricks/setup/04_optional_serve_custom_embedding.py` | Optional: serves your fine-tuned `HarishMaths/Hotel-Policy-Embedding` so retrieval matches the old app |
| `databricks_app/` | The Databricks App: `app.py` (UI), `app.yaml` (config), `aurora_rag/` (retrieval, generation, logging) |

## Setup (one time)

1. **Add the repo to the workspace** as a Git folder (Workspace → Create → Git folder → this repo URL).
2. **Run `01_load_policy_chunks`.** Set the `catalog` and `schema` widgets; the default is `main.aurora_stay`.
3. **Optional: run `04_optional_serve_custom_embedding`** if you want to keep your fine-tuned embedding model.
4. **Run `02_create_vector_search_index`.** Set `embedding_endpoint` to `databricks-gte-large-en` or to the endpoint from step 3. The first run takes about 10–15 minutes while the endpoint starts.
5. **Run `03_create_chat_log_tables`** (leave `app_service_principal` empty for now).
6. **Create the app:** Compute → Apps → Create app → Custom, and point it at the `databricks_app` folder of the Git folder. Add two resources:
   * **SQL warehouse**, key `sql-warehouse`, permission *Can use*. A serverless warehouse is recommended.
   * **Serving endpoint**, key `serving-endpoint`, permission *Can query*: the chat model, e.g. `databricks-meta-llama-3-3-70b-instruct`, or any chat endpoint listed on your workspace's Serving page.
7. **Grant the app's service principal access:** copy its application id from the app's *Authorization* tab into the `app_service_principal` widget of notebook 03 and re-run it. That grants USE on the catalog and schema, SELECT on the index, SELECT/MODIFY on the log tables, and CAN EDIT on the experiment.
8. **Deploy** the app. If your catalog, schema or experiment names differ from the defaults, edit them in `app.yaml` first.

## What gets logged

**`chat_logs`** (one row per question):

* `log_id`, `event_ts`, `session_id`, `user_email` (the signed-in user, from Databricks Apps headers)
* `query`, `answer`, `status` (`success`/`error`), `error_message`
* `retrieved_chunks`: an array of `{chunk_id, source, content, score}`
* `k`, `llm_endpoint`, `vs_index`, `temperature`, `top_p`, `max_tokens`
* `retrieval_ms`, `generation_ms`, `total_ms`, `prompt_tokens`, `completion_tokens`
* `mlflow_trace_id`, to jump to the full trace in the experiment
* `app_version`

**`chat_feedback`**: thumbs up/down from the app (`rating` 1/0), joined to `chat_logs` on `log_id`. The rating is also attached to the MLflow trace as `user_thumbs_up` feedback.

**`chat_logs_enriched`** (view): logs plus the latest feedback, `n_chunks`, `chunk_sources`, and an `unanswered` flag (true when the model gave the "not enough information" reply). This view is the easiest place to start a dashboard.

**MLflow traces** (experiment `/Shared/aurora-stay-rag`): one trace per question, with a `vector_search` retriever span (documents and scores) and an `llm` span (full prompt, answer, token counts), tagged with the session and user.

Logging never blocks or breaks a chat. Delta inserts run on a background thread, and any failure is printed to the app's **Logs** tab.

Example queries:

```sql
-- Questions the policies could not answer
SELECT event_ts, user_email, query FROM main.aurora_stay.chat_logs_enriched
WHERE unanswered ORDER BY event_ts DESC;

-- Thumbs-down answers with the chunks that were retrieved
SELECT query, answer, chunk_sources, feedback_comment FROM main.aurora_stay.chat_logs_enriched
WHERE rating = 0;
```

## Updating policies

Replace `data/policy_chunks.jsonl` (or write new chunks straight into `policy_chunks`), re-run notebook 01, then run notebook 02. It triggers an index sync, which re-embeds only the rows that changed.

## Running locally against the workspace

```bash
cd databricks_app
pip install -r requirements.txt
export DATABRICKS_CONFIG_PROFILE=<your profile>   # or DATABRICKS_HOST + DATABRICKS_TOKEN
export SQL_WAREHOUSE_ID=<warehouse id> LLM_ENDPOINT=databricks-meta-llama-3-3-70b-instruct
streamlit run app.py
```

Tests run offline with fake clients: `pip install pytest mlflow && python -m pytest -q tests`.
