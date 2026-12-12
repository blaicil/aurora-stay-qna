"""Write chat questions, answers and feedback to Delta tables through a SQL warehouse.

Writes run on a background thread so a cold or busy warehouse never slows the chat.
A failed write is printed to the app log (visible under the app's Logs tab) and
never breaks the user's answer.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementParameterListItem, StatementState

CHUNKS_SCHEMA = "array<struct<chunk_id int, source string, content string, score double>>"


@dataclass
class ChatLogRecord:
    log_id: str
    session_id: str
    user_email: str | None
    query: str
    answer: str | None
    status: str  # "success" | "error"
    error_message: str | None
    retrieved_chunks: list[dict] = field(default_factory=list)
    k: int | None = None
    llm_endpoint: str | None = None
    vs_index: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    retrieval_ms: int | None = None
    generation_ms: int | None = None
    total_ms: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    mlflow_trace_id: str | None = None
    app_version: str | None = None
    event_ts: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


def _param(name: str, value, sql_type: str) -> StatementParameterListItem:
    # A None value binds as SQL NULL.
    return StatementParameterListItem(
        name=name, value=None if value is None else str(value), type=sql_type
    )


class DeltaChatLogger:
    def __init__(
        self,
        client: WorkspaceClient,
        warehouse_id: str,
        chat_log_table: str,
        feedback_table: str,
        max_workers: int = 2,
    ):
        self.client = client
        self.warehouse_id = warehouse_id
        self.chat_log_table = chat_log_table
        self.feedback_table = feedback_table
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="chatlog")

    # ---------------------------------------------------------------- public API

    def log_chat(self, record: ChatLogRecord) -> Future:
        return self._pool.submit(self._insert_chat, record)

    def log_feedback(self, log_id: str, session_id: str, user_email: str | None,
                     rating: int, comment: str | None = None) -> Future:
        return self._pool.submit(
            self._insert_feedback, log_id, session_id, user_email, rating, comment
        )

    # ---------------------------------------------------------------- internals

    def _insert_chat(self, r: ChatLogRecord) -> None:
        statement = f"""
            INSERT INTO {self.chat_log_table} (
                log_id, event_ts, session_id, user_email, query, answer, status, error_message,
                retrieved_chunks, k, llm_endpoint, vs_index, temperature, top_p, max_tokens,
                retrieval_ms, generation_ms, total_ms, prompt_tokens, completion_tokens,
                mlflow_trace_id, app_version
            ) VALUES (
                :log_id, :event_ts, :session_id, :user_email, :query, :answer, :status, :error_message,
                from_json(:retrieved_chunks, '{CHUNKS_SCHEMA}'), :k, :llm_endpoint, :vs_index,
                :temperature, :top_p, :max_tokens,
                :retrieval_ms, :generation_ms, :total_ms, :prompt_tokens, :completion_tokens,
                :mlflow_trace_id, :app_version
            )
        """
        params = [
            _param("log_id", r.log_id, "STRING"),
            _param("event_ts", r.event_ts.strftime("%Y-%m-%d %H:%M:%S.%f"), "TIMESTAMP"),
            _param("session_id", r.session_id, "STRING"),
            _param("user_email", r.user_email, "STRING"),
            _param("query", r.query, "STRING"),
            _param("answer", r.answer, "STRING"),
            _param("status", r.status, "STRING"),
            _param("error_message", r.error_message, "STRING"),
            _param("retrieved_chunks", json.dumps(r.retrieved_chunks, ensure_ascii=False), "STRING"),
            _param("k", r.k, "INT"),
            _param("llm_endpoint", r.llm_endpoint, "STRING"),
            _param("vs_index", r.vs_index, "STRING"),
            _param("temperature", r.temperature, "DOUBLE"),
            _param("top_p", r.top_p, "DOUBLE"),
            _param("max_tokens", r.max_tokens, "INT"),
            _param("retrieval_ms", r.retrieval_ms, "INT"),
            _param("generation_ms", r.generation_ms, "INT"),
            _param("total_ms", r.total_ms, "INT"),
            _param("prompt_tokens", r.prompt_tokens, "INT"),
            _param("completion_tokens", r.completion_tokens, "INT"),
            _param("mlflow_trace_id", r.mlflow_trace_id, "STRING"),
            _param("app_version", r.app_version, "STRING"),
        ]
        self._execute(statement, params, what=f"chat log {r.log_id}")

    def _insert_feedback(self, log_id, session_id, user_email, rating, comment) -> None:
        statement = f"""
            INSERT INTO {self.feedback_table}
                (log_id, event_ts, session_id, user_email, rating, comment)
            VALUES (:log_id, current_timestamp(), :session_id, :user_email, :rating, :comment)
        """
        params = [
            _param("log_id", log_id, "STRING"),
            _param("session_id", session_id, "STRING"),
            _param("user_email", user_email, "STRING"),
            _param("rating", rating, "INT"),
            _param("comment", comment, "STRING"),
        ]
        self._execute(statement, params, what=f"feedback for {log_id}")

    def _execute(self, statement: str, params, what: str) -> None:
        try:
            resp = self.client.statement_execution.execute_statement(
                statement=statement,
                warehouse_id=self.warehouse_id,
                parameters=params,
                wait_timeout="50s",  # long enough for a serverless warehouse to wake up
            )
            state = resp.status.state if resp.status else None
            if state == StatementState.FAILED:
                msg = resp.status.error.message if resp.status.error else "unknown error"
                print(f"[chat_logger] Failed to write {what}: {msg}", file=sys.stderr)
            elif state not in (StatementState.SUCCEEDED, None):
                # PENDING/RUNNING after the wait: the warehouse will finish it on its own.
                print(f"[chat_logger] {what} still {state.value} after wait", file=sys.stderr)
        except Exception as exc:  # never let logging break the app
            print(f"[chat_logger] Error writing {what}: {exc!r}", file=sys.stderr)
