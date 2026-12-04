"""Chunk headers, parent windows and figure descriptions at ingest time."""
import pytest
from langchain_core.documents import Document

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
