"""Aurora Stay policy Q&A on Databricks."""

from __future__ import annotations

from databricks.sdk import WorkspaceClient

from .chat_logger import DeltaChatLogger
from .config import Settings, get_settings
from .generator import ServingEndpointGenerator
from .pipeline import AuroraRag, RagResult, setup_mlflow_tracing
from .retriever import Chunk, VectorSearchRetriever

__all__ = ["AuroraRag", "RagResult", "Chunk", "Settings", "build_rag", "get_settings"]


def build_rag(settings: Settings | None = None, client: WorkspaceClient | None = None) -> AuroraRag:
    """Wire up the pipeline from environment settings.

    Inside a Databricks App, WorkspaceClient() picks up the app service principal's
    credentials automatically; locally it uses your ~/.databrickscfg profile.
    """
    settings = settings or get_settings()
    client = client or WorkspaceClient()

    chat_logger = None
    if settings.enable_delta_logging and settings.sql_warehouse_id:
        chat_logger = DeltaChatLogger(
            client,
            warehouse_id=settings.sql_warehouse_id,
            chat_log_table=settings.chat_log_table,
            feedback_table=settings.feedback_table,
        )

    return AuroraRag(
        settings=settings,
        retriever=VectorSearchRetriever(client, settings.vs_index_name, settings.vs_query_type),
        generator=ServingEndpointGenerator(client, settings.llm_endpoint),
        chat_logger=chat_logger,
        tracing=setup_mlflow_tracing(settings),
    )
