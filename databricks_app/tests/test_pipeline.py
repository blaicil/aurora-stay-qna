"""Offline tests for the Databricks RAG pipeline, using fake workspace clients.

Run from databricks_app/:  python -m pytest -q tests
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from databricks.sdk.service.sql import StatementState, StatementStatus, StatementResponse
from databricks.sdk.service.vectorsearch import (
    ColumnInfo, QueryVectorIndexResponse, ResultData, ResultManifest,
)

from aurora_rag.chat_logger import DeltaChatLogger
from aurora_rag.config import Settings
from aurora_rag.generator import NOT_ENOUGH_INFO, ServingEndpointGenerator, build_prompt
from aurora_rag.pipeline import AuroraRag
from aurora_rag.retriever import VectorSearchRetriever, _parse_response


# ----------------------------------------------------------------- fakes

class FakeIndexes:
    def __init__(self):
        self.calls = []

    def query_index(self, **kwargs):
        self.calls.append(kwargs)
        return QueryVectorIndexResponse(
            manifest=ResultManifest(columns=[ColumnInfo("chunk_id"), ColumnInfo("source"),
                                             ColumnInfo("content"), ColumnInfo("score")]),
            result=ResultData(row_count=2, data_array=[
                ["12.0", "pets.pdf", "Pet fee is $75 per stay.", 0.91],
                [40, "parking.pdf", "Valet parking is $45 per night.", 0.55],
            ][: kwargs["num_results"]]),
        )


class FakeOpenAI:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("endpoint down")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="The pet fee is $75 per stay."))],
            usage=SimpleNamespace(prompt_tokens=321, completion_tokens=12),
        )


class FakeStatements:
    def __init__(self):
        self.calls = []

    def execute_statement(self, **kwargs):
        self.calls.append(kwargs)
        return StatementResponse(status=StatementStatus(state=StatementState.SUCCEEDED))


class FakeWorkspace:
    def __init__(self, llm_fail=False):
        self.vector_search_indexes = FakeIndexes()
        self.statement_execution = FakeStatements()
        self._openai = FakeOpenAI(fail=llm_fail)
        self.serving_endpoints = SimpleNamespace(get_open_ai_client=lambda: self._openai)


def make_rag(ws, tracing=False):
    settings = Settings(vs_index_name="cat.sch.idx", llm_endpoint="my-llm",
                        sql_warehouse_id="wh1", chat_log_table="cat.sch.chat_logs",
                        feedback_table="cat.sch.chat_feedback",
                        enable_mlflow_tracing=tracing)
    logger = DeltaChatLogger(ws, "wh1", settings.chat_log_table, settings.feedback_table)
    rag = AuroraRag(settings,
                    VectorSearchRetriever(ws, settings.vs_index_name, "HYBRID"),
                    ServingEndpointGenerator(ws, settings.llm_endpoint),
                    chat_logger=logger, tracing=tracing)
    return rag, logger


def params_of(call):
    return {p.name: (p.value, p.type) for p in call["parameters"]}


# ----------------------------------------------------------------- tests

def test_parse_response_handles_string_ids_and_scores():
    chunks = _parse_response(FakeIndexes().query_index(num_results=2))
    assert [c.chunk_id for c in chunks] == [12, 40]
    assert chunks[0].source == "pets.pdf" and chunks[0].score == pytest.approx(0.91)


def test_parse_response_empty():
    assert _parse_response(QueryVectorIndexResponse(result=ResultData(data_array=None))) == []


def test_prompt_keeps_original_rules():
    prompt = build_prompt("pet fee?", ["Content:\nx"])
    assert "Use ONLY the information" in prompt and NOT_ENOUGH_INFO in prompt
    assert "pet fee?" in prompt


def test_answer_end_to_end_logs_to_delta():
    ws = FakeWorkspace()
    rag, logger = make_rag(ws)
    result = rag.answer("What is the pet fee?", k=2, temperature=0.2, max_tokens=256,
                        session_id="s1", user_email="a@b.com")
    logger._pool.shutdown(wait=True)

    assert result.answer == "The pet fee is $75 per stay."
    assert len(result.chunks) == 2

    vs_call = ws.vector_search_indexes.calls[0]
    assert vs_call["index_name"] == "cat.sch.idx" and vs_call["num_results"] == 2
    assert vs_call["query_type"] == "HYBRID"

    llm_call = ws._openai.calls[0]
    assert llm_call["model"] == "my-llm" and llm_call["temperature"] == 0.2
    assert "Pet fee is $75 per stay." in llm_call["messages"][0]["content"]

    [sql] = ws.statement_execution.calls
    assert "INSERT INTO cat.sch.chat_logs" in sql["statement"] and sql["warehouse_id"] == "wh1"
    p = params_of(sql)
    assert p["log_id"][0] == result.log_id
    assert p["status"] == ("success", "STRING")
    assert p["user_email"][0] == "a@b.com" and p["session_id"][0] == "s1"
    assert p["k"] == ("2", "INT") and p["prompt_tokens"] == ("321", "INT")
    assert p["error_message"] == (None, "STRING")
    chunks = json.loads(p["retrieved_chunks"][0])
    assert chunks[0]["chunk_id"] == 12 and chunks[0]["source"] == "pets.pdf"
    # every :named marker in the SQL has a bound parameter
    import re
    assert set(re.findall(r":(\w+)", sql["statement"])) <= set(p)


def test_llm_failure_is_logged_and_raised():
    ws = FakeWorkspace(llm_fail=True)
    rag, logger = make_rag(ws)
    with pytest.raises(RuntimeError):
        rag.answer("pet fee?", session_id="s1")
    logger._pool.shutdown(wait=True)
    p = params_of(ws.statement_execution.calls[0])
    assert p["status"][0] == "error" and "endpoint down" in p["error_message"][0]
    assert p["answer"] == (None, "STRING")


def test_logging_failure_does_not_break_answer():
    ws = FakeWorkspace()
    def boom(**_):
        raise ConnectionError("warehouse unreachable")
    ws.statement_execution.execute_statement = boom
    rag, logger = make_rag(ws)
    assert rag.answer("pet fee?").answer.startswith("The pet fee")
    logger._pool.shutdown(wait=True)


def test_feedback_insert():
    ws = FakeWorkspace()
    rag, logger = make_rag(ws)
    rag.record_feedback("log-1", "s1", "a@b.com", rating=0, comment="wrong fee")
    logger._pool.shutdown(wait=True)
    [sql] = ws.statement_execution.calls
    assert "INSERT INTO cat.sch.chat_feedback" in sql["statement"]
    assert params_of(sql)["rating"] == ("0", "INT")


def test_tracing_records_spans(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    ws = FakeWorkspace()
    rag, logger = make_rag(ws, tracing=True)
    result = rag.answer("What is the pet fee?", session_id="s1", user_email="a@b.com")
    logger._pool.shutdown(wait=True)
    assert result.trace_id
    trace = mlflow.get_trace(result.trace_id, flush=True)
    names = {s.name for s in trace.data.spans}
    assert {"aurora_rag", "vector_search", "llm"} <= names
    assert params_of(ws.statement_execution.calls[0])["mlflow_trace_id"][0] == result.trace_id
    trace_tags = trace.info.tags
    assert trace_tags.get("session_id") == "s1"
    retriever_span = next(s for s in trace.data.spans if s.name == "vector_search")
    assert retriever_span.span_type == "RETRIEVER" and len(retriever_span.outputs) == 2


def test_noop_trace_id_is_not_logged(monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from contextlib import contextmanager

    class NoOp:
        trace_id = "MLFLOW_NO_OP_SPAN_TRACE_ID"
        def set_inputs(self, *_): pass
        def set_outputs(self, *_): pass
        def set_attribute(self, *_): pass

    @contextmanager
    def noop_span(**_):
        yield NoOp()

    monkeypatch.setattr(mlflow, "start_span", noop_span)
    ws = FakeWorkspace()
    rag, logger = make_rag(ws, tracing=True)
    assert rag.answer("pet fee?").trace_id is None
    logger._pool.shutdown(wait=True)
    assert params_of(ws.statement_execution.calls[0])["mlflow_trace_id"][0] is None
