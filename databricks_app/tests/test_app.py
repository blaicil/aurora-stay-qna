"""Render the Streamlit app headlessly with a fake pipeline."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))

import sys
from pathlib import Path

import pytest

APP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_DIR))

st_testing = pytest.importorskip("streamlit.testing.v1")

import aurora_rag
from test_pipeline import FakeWorkspace, make_rag

def test_chat_flow(monkeypatch):
    ws = FakeWorkspace()
    rag, logger = make_rag(ws)
    monkeypatch.setattr(aurora_rag, "build_rag", lambda *a, **k: rag)

    at = st_testing.AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception
    at.chat_input[0].set_value("What is the pet fee?").run()
    assert not at.exception
    assert any("The pet fee is $75" in m.value for m in at.markdown)

    logger._pool.shutdown(wait=True)
    assert len(ws.statement_execution.calls) == 1
