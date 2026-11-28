"""Contextual chunks, parent windows, unchanged-file skipping, figures, feedback, MCP, eval gate."""
import io
import json

import pytest
from langchain_core.documents import Document

from halo.core import feedback
from halo.core.config import settings
from halo.rag import ingest
from halo.rag.vectorstore import expand_parents

MD = "# Atlas X2 Manual\n\n## Warranty\nThe warranty period is 24 months from purchase.\n"


def test_header_mode_names_document_and_section():
    chunks = ingest.build_chunks([Document(page_content=MD, metadata={"source": "atlas.md", "page": 1})],
                                 "atlas.md", mode="header", parent_size=0)
    last = chunks[-1]
    assert last.page_content.startswith("[atlas.md · Warranty]\n")
    assert last.metadata["context"] == "[atlas.md · Warranty]"
    assert len({c.metadata["chunk_id"] for c in chunks}) == len(chunks)


def test_off_mode_keeps_raw_text():
    chunks = ingest.build_chunks([Document(page_content="plain text", metadata={"source": "a.txt", "page": 1})],
                                 "a.txt", mode="off", parent_size=0)
    assert chunks[0].page_content == "plain text" and "context" not in chunks[0].metadata


def test_pdf_header_includes_page():
    chunks = ingest.build_chunks([Document(page_content="Some text.", metadata={"source": "r.pdf", "page": 3})],
                                 "r.pdf", mode="header", parent_size=0)
    assert chunks[0].page_content.startswith("[r.pdf · p.3]")


def test_llm_mode_adds_summary(monkeypatch):
    monkeypatch.setattr(ingest, "_llm_context", lambda doc, chunk: "Warranty terms of the Atlas X2.")
    chunks = ingest.build_chunks([Document(page_content=MD, metadata={"source": "atlas.md", "page": 1})],
                                 "atlas.md", mode="llm", parent_size=0)
    assert "Warranty terms of the Atlas X2." in chunks[-1].metadata["context"]


def test_parent_window_and_expansion(monkeypatch):
    monkeypatch.setattr(settings, "CHUNK_SIZE", 60)
    monkeypatch.setattr(settings, "CHUNK_OVERLAP", 0)
    text = " ".join(f"Sentence number {i} is here." for i in range(40))
    chunks = ingest.build_chunks([Document(page_content=text, metadata={"source": "a.txt", "page": 1})],
                                 "a.txt", mode="off", parent_size=300)
    mid = chunks[len(chunks) // 2]
    parent = mid.metadata["parent"]
    assert mid.page_content in parent and 250 <= len(parent) <= 300
    items = [{"content": c.page_content, "metadata": c.metadata} for c in (mid, mid)]
    out = expand_parents(items)
    assert len(out) == 1 and out[0]["content"] == parent and out[0]["matched"] == mid.page_content


def test_figures_described_when_vision_model_set(tmp_path, monkeypatch):
    img = tmp_path / "chart.png"
    img.write_bytes(b"\x89PNG fake")
    monkeypatch.setattr(settings, "VISION_MODEL", "llava")
    monkeypatch.setattr(ingest, "ocr_image", lambda p: (_ for _ in ()).throw(RuntimeError("no tesseract")))
    monkeypatch.setattr(ingest, "describe_image", lambda png: "Bar chart: revenue rose from 2 to 5 M USD.")
    docs = ingest.load_file_with_metadata(str(img), "chart.png")
    assert docs[0].metadata["content_type"] == "figure" and "revenue rose" in docs[0].page_content


def test_pdf_figure_inserted_after_its_page(tmp_path, monkeypatch):
    pytest.importorskip("reportlab")
    from reportlab.pdfgen import canvas

    path = tmp_path / "r.pdf"
    c = canvas.Canvas(str(path))
    for n in (1, 2):
        c.drawString(72, 720, f"Page {n} has enough text to skip OCR entirely here.")
        c.showPage()
    c.save()
    monkeypatch.setattr(settings, "VISION_MODEL", "gpt-4o-mini")
    monkeypatch.setattr(ingest, "pdf_pages_with_figures", lambda p: [1])
    monkeypatch.setattr(ingest, "render_pdf_page_png", lambda p, n: b"png")
    monkeypatch.setattr(ingest, "describe_image", lambda png: "Line chart of uptime.")
    docs = ingest.load_file_with_metadata(str(path), "r.pdf")
    kinds = [(d.metadata["page"], d.metadata.get("content_type")) for d in docs]
    assert kinds == [(1, None), (1, "figure"), (2, None)]


def test_feedback_record_summary_export(tmp_path):
    path = str(tmp_path / "fb.jsonl")
    feedback.record({"question": "Q1", "answer": "A1", "rating": "up"}, path)
    feedback.record({"question": "Q2", "answer": "bad", "rating": "down", "comment": "wrong page"}, path)
    feedback.record({"question": "q2", "answer": "bad", "rating": "down"}, path)
    s = feedback.summary(path)
    assert (s["total"], s["up"], s["down"]) == (3, 1, 2) and s["satisfaction"] == pytest.approx(0.3333, abs=1e-3)
    rows = feedback.export_eval_rows(path)
    assert rows == [{"question": "Q2", "reference": "", "note": "wrong page"}]
    assert {"question": "Q1", "reference": "A1"} in feedback.export_eval_rows(path, include_up=True)


def test_mcp_protocol_roundtrip(monkeypatch):
    from halo import mcp_server

    monkeypatch.setitem(mcp_server.HANDLERS, "ask", lambda a: f"answer to {a['question']}")
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "ask", "arguments": {"question": "hi"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nope"}},
        {"jsonrpc": "2.0", "id": 5, "method": "bogus"},
    ]
    out = io.StringIO()
    mcp_server.serve(io.StringIO("\n".join(json.dumps(m) for m in lines) + "\nnot json\n"), out)
    resp = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [r["id"] for r in resp] == [1, 2, 3, 4, 5, None]          # no reply to the notification
    assert resp[0]["result"]["protocolVersion"] == "2024-11-05"
    assert {t["name"] for t in resp[1]["result"]["tools"]} == {"ask", "search", "list_documents"}
    assert resp[2]["result"]["content"][0]["text"] == "answer to hi" and not resp[2]["result"]["isError"]
    assert resp[3]["error"]["code"] == -32602 and resp[4]["error"]["code"] == -32601
    assert resp[5]["error"]["code"] == -32700


def test_mcp_tool_errors_are_results():
    from halo import mcp_server

    r = mcp_server.handle({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                           "params": {"name": "search", "arguments": {"query": ""}}})
    assert r["result"]["isError"] and "query is required" in r["result"]["content"][0]["text"]


def test_retrieval_benchmark_gate():
    from evals import retrieval_eval

    rows = retrieval_eval.load_rows(retrieval_eval.os.path.join(retrieval_eval.HERE, "retrieval.jsonl"))
    off = retrieval_eval.evaluate(retrieval_eval.os.path.join(retrieval_eval.HERE, "corpus"), rows, "off", 3, 120)
    header = retrieval_eval.evaluate(retrieval_eval.os.path.join(retrieval_eval.HERE, "corpus"), rows, "header", 3, 120)
    assert header["hit_rate"] >= 0.9 and header["mrr"] > off["mrr"]
    assert retrieval_eval.main(["--min-hit-rate", "1.01"]) == 1
