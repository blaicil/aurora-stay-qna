"""End-to-end RAG pipeline: retrieve -> generate -> log (MLflow trace + Delta row)."""

from __future__ import annotations

import sys
import time
import uuid
from contextlib import nullcontext
from dataclasses import dataclass

from .chat_logger import ChatLogRecord, DeltaChatLogger
from .config import Settings
from .generator import ServingEndpointGenerator, build_prompt
from .retriever import Chunk, VectorSearchRetriever

try:
    import mlflow
    from mlflow.entities import AssessmentSource, Document
except ImportError:  # tracing is optional
    mlflow = None


@dataclass
class RagResult:
    log_id: str
    answer: str
    chunks: list[Chunk]
    trace_id: str | None
    total_ms: int


def setup_mlflow_tracing(settings: Settings) -> bool:
    """Point MLflow at the workspace experiment. Returns True if tracing is on."""
    if not settings.enable_mlflow_tracing or mlflow is None:
        return False
    try:
        mlflow.set_tracking_uri("databricks")
        mlflow.set_experiment(settings.mlflow_experiment)
        return True
    except Exception as exc:
        print(f"[pipeline] MLflow tracing disabled: {exc!r}", file=sys.stderr)
        return False


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


class AuroraRag:
    def __init__(
        self,
        settings: Settings,
        retriever: VectorSearchRetriever,
        generator: ServingEndpointGenerator,
        chat_logger: DeltaChatLogger | None = None,
        tracing: bool = False,
    ):
        self.settings = settings
        self.retriever = retriever
        self.generator = generator
        self.chat_logger = chat_logger
        self.tracing = tracing and mlflow is not None

    def _span(self, name: str, span_type: str):
        if self.tracing:
            return mlflow.start_span(name=name, span_type=span_type)
        return nullcontext(None)

    def answer(
        self,
        query: str,
        *,
        k: int = 2,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 512,
        session_id: str = "",
        user_email: str | None = None,
    ) -> RagResult:
        log_id = str(uuid.uuid4())
        start = time.perf_counter()
        chunks: list[Chunk] = []
        answer_text: str | None = None
        retrieval_ms = generation_ms = None
        prompt_tokens = completion_tokens = None
        trace_id = None
        error: Exception | None = None

        with self._span("aurora_rag", "CHAIN") as root:
            if root is not None:
                # MLflow hands back a no-op span when it cannot start a trace
                # (e.g. missing experiment permissions); don't log its placeholder id.
                tid = getattr(root, "trace_id", None)
                trace_id = tid if tid and "NO_OP" not in tid else None
                root.set_inputs({"query": query, "k": k, "temperature": temperature,
                                 "top_p": top_p, "max_tokens": max_tokens})
                try:
                    mlflow.update_current_trace(
                        tags={"log_id": log_id, "session_id": session_id,
                              "app_version": self.settings.app_version},
                        session_id=session_id or None,
                        user=user_email or None,
                    )
                except Exception:
                    pass

            try:
                # ---- Retrieval
                t = time.perf_counter()
                with self._span("vector_search", "RETRIEVER") as span:
                    if span is not None:
                        span.set_inputs({"query": query, "k": k,
                                         "index": self.settings.vs_index_name})
                    chunks = self.retriever.retrieve(query, k=k)
                    if span is not None:
                        span.set_outputs([
                            Document(page_content=c.content,
                                     metadata={"source": c.source, "chunk_id": c.chunk_id,
                                               "score": c.score},
                                     id=str(c.chunk_id))
                            for c in chunks
                        ])
                retrieval_ms = _ms(t)

                # ---- Generation
                prompt = build_prompt(query, [c.as_prompt_text() for c in chunks])
                t = time.perf_counter()
                with self._span("llm", "CHAT_MODEL") as span:
                    if span is not None:
                        span.set_inputs({"endpoint": self.settings.llm_endpoint,
                                         "messages": [{"role": "user", "content": prompt}]})
                    gen = self.generator.generate(prompt, temperature=temperature,
                                                  top_p=top_p, max_tokens=max_tokens)
                    if span is not None:
                        span.set_outputs({"content": gen.text,
                                          "prompt_tokens": gen.prompt_tokens,
                                          "completion_tokens": gen.completion_tokens})
                generation_ms = _ms(t)
                answer_text = gen.text
                prompt_tokens, completion_tokens = gen.prompt_tokens, gen.completion_tokens

                if root is not None:
                    root.set_outputs({"answer": answer_text})
            except Exception as exc:
                error = exc
                if root is not None:
                    root.set_attribute("error", repr(exc))

        total_ms = _ms(start)

        if self.chat_logger is not None:
            self.chat_logger.log_chat(ChatLogRecord(
                log_id=log_id,
                session_id=session_id,
                user_email=user_email,
                query=query,
                answer=answer_text,
                status="error" if error else "success",
                error_message=repr(error) if error else None,
                retrieved_chunks=[c.to_dict() for c in chunks],
                k=k,
                llm_endpoint=self.settings.llm_endpoint,
                vs_index=self.settings.vs_index_name,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                retrieval_ms=retrieval_ms,
                generation_ms=generation_ms,
                total_ms=total_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                mlflow_trace_id=trace_id,
                app_version=self.settings.app_version,
            ))

        if error is not None:
            raise error

        return RagResult(log_id=log_id, answer=answer_text or "", chunks=chunks,
                         trace_id=trace_id, total_ms=total_ms)

    def record_feedback(self, log_id: str, session_id: str, user_email: str | None,
                        rating: int, comment: str | None = None, trace_id: str | None = None):
        if self.chat_logger is not None:
            self.chat_logger.log_feedback(log_id, session_id, user_email, rating, comment)
        if self.tracing and trace_id:
            try:
                mlflow.log_feedback(trace_id=trace_id, name="user_thumbs_up",
                                    value=bool(rating), rationale=comment,
                                    source=AssessmentSource(
                                        source_type="HUMAN", source_id=user_email or "unknown"))
            except Exception as exc:
                print(f"[pipeline] Could not attach feedback to trace: {exc!r}", file=sys.stderr)
