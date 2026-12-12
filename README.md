# aurora-stay-qna
Aurora RAG: a question-answering assistant for Aurora Stay hotel policies.

There are two deployments in this repo:

* **Databricks (current):** `databricks_app/` and `databricks/`. Uses Vector Search for retrieval and Model Serving for answers, runs as a Databricks App, and logs every chat to Delta tables and MLflow traces. Setup steps are in [databricks/README.md](databricks/README.md).
* **Original Docker version:** `backend/` (Flask + FAISS + OpenAI) and `frontend/` (Streamlit). It is unchanged and still works as before.
