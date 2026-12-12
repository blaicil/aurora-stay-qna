"""Runtime configuration, read from environment variables (set in app.yaml)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default


def _env_bool(name: str, default: bool) -> bool:
    value = _env(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True)
class Settings:
    # Retrieval: Databricks Vector Search
    vs_index_name: str = field(
        default_factory=lambda: _env("VS_INDEX_NAME", "main.aurora_stay.policy_chunks_index")
    )
    # ANN (pure vector) or HYBRID (vector + keyword). HYBRID helps with policy codes like "AS-02".
    vs_query_type: str = field(default_factory=lambda: _env("VS_QUERY_TYPE", "HYBRID"))

    # Generation: Databricks Model Serving (Foundation Model API or external model endpoint)
    llm_endpoint: str = field(
        default_factory=lambda: _env("LLM_ENDPOINT", "databricks-meta-llama-3-3-70b-instruct")
    )

    # Logging: Delta tables via a SQL warehouse
    sql_warehouse_id: str | None = field(default_factory=lambda: _env("SQL_WAREHOUSE_ID"))
    chat_log_table: str = field(
        default_factory=lambda: _env("CHAT_LOG_TABLE", "main.aurora_stay.chat_logs")
    )
    feedback_table: str = field(
        default_factory=lambda: _env("FEEDBACK_TABLE", "main.aurora_stay.chat_feedback")
    )
    enable_delta_logging: bool = field(
        default_factory=lambda: _env_bool("ENABLE_DELTA_LOGGING", True)
    )

    # Logging: MLflow tracing
    enable_mlflow_tracing: bool = field(
        default_factory=lambda: _env_bool("ENABLE_MLFLOW_TRACING", True)
    )
    mlflow_experiment: str = field(
        default_factory=lambda: _env("MLFLOW_EXPERIMENT_NAME", "/Shared/aurora-stay-rag")
    )

    app_version: str = field(default_factory=lambda: _env("APP_VERSION", "databricks-v1"))


def get_settings() -> Settings:
    return Settings()
