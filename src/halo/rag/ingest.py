import argparse
import hashlib
import os
import shutil
from typing import Callable, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from halo.core.config import settings
from halo.core.log import get_logger
from halo.rag.extract import (
    IMAGE_EXTENSIONS,
    describe_image,
    extract_pdf_tables,
    ocr_available,
    ocr_image,
    ocr_pdf_page,
    pdf_pages_with_figures,
    render_pdf_page_png,
)
from halo.rag.vectorstore import get_bm25_index, get_vectorstore

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = (".pdf", ".txt", ".md") + IMAGE_EXTENSIONS


def chunk_id(source: str, page, index: int, content: str) -> str:
    raw = f"{source}|{page}|{index}|{content}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:24]


def _figure_docs(file_path: str, source: str, pages: List[int]) -> List[Document]:
    """One chunk per page with a chart/figure, described by VISION_MODEL."""
    out = []
    for n in pages[: settings.VISION_MAX_PAGES]:
        try:
            png = render_pdf_page_png(file_path, n) if n else open(file_path, "rb").read()
            text = describe_image(png)
        except Exception:
            logger.exception("Figure description failed on %s page %s", source, n)
            continue
        if text:
            out.append(Document(page_content=f"Figure on page {n or 1}:\n\n{text}",
                                metadata={"source": source, "page": n or 1, "content_type": "figure"}))
    return out


def _read_text(path: str) -> str:
    with open(path, "rb") as f:
        raw = f.read()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):  # UTF-16 byte-order mark
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")  # common for Windows-made text files


def load_file_with_metadata(file_path: str, source_name: str | None = None) -> List[Document]:
    """Load a file into Documents: one per PDF page (plus one per PDF table), one per text file,
    one per image (via OCR). Scanned PDF pages are OCR'd when Tesseract is available."""
    ext = os.path.splitext(file_path)[1].lower()
    source = source_name or os.path.basename(file_path)

    if ext == ".pdf":
        from pypdf import PdfReader

        docs = []
        scanned = 0
        tables = extract_pdf_tables(file_path)
        for number, page in enumerate(PdfReader(file_path).pages, start=1):  # 1-based, as readers see it
            text = (page.extract_text() or "").strip()
            meta = {"source": source, "page": number}
            if len(text) < settings.OCR_MIN_CHARS:
                if ocr_available():
                    try:
                        ocr_text = ocr_pdf_page(file_path, number).strip()
                    except Exception:
                        logger.exception("OCR failed on %s page %d", source, number)
                        ocr_text = ""
                    if len(ocr_text) > len(text):
                        text, meta = ocr_text, {**meta, "ocr": True}
                else:
                    scanned += 1
            if text:
                docs.append(Document(page_content=text, metadata=meta))
            for i, md in enumerate(tables.get(number, []), start=1):  # tables right after their page
                docs.append(Document(page_content=f"Table {i} on page {number}:\n\n{md}",
                                     metadata={"source": source, "page": number, "content_type": "table"}))
        if settings.VISION_MODEL:
            figures = _figure_docs(file_path, source, pdf_pages_with_figures(file_path))
            for fig in figures:  # keep each figure right after its page
                at = max((i for i, d in enumerate(docs) if d.metadata.get("page") == fig.metadata["page"]),
                         default=len(docs) - 1)
                docs.insert(at + 1, fig)
        if scanned:
            logger.warning("%s: %d page(s) have no text layer and OCR is unavailable (install Tesseract)",
                           source, scanned)
        return docs
    if ext in IMAGE_EXTENSIONS:
        docs = []
        try:
            text = ocr_image(file_path).strip()
        except RuntimeError:
            if not settings.VISION_MODEL:
                raise
            text = ""
        if text:
            docs.append(Document(page_content=text, metadata={"source": source, "page": 1, "ocr": True}))
        if settings.VISION_MODEL:
            docs += _figure_docs(file_path, source, [0])
        return docs
    if ext in (".txt", ".md"):
        text = _read_text(file_path)
        return [Document(page_content=text, metadata={"source": source, "page": 1})] if text.strip() else []
    raise ValueError(f"Unsupported file format: {ext}")


def list_sources():
    """Indexed documents with their chunk and page counts."""
    return get_bm25_index().sources()


def delete_source(source: str) -> int:
    """Remove all chunks of a source from both indexes. Returns the number of chunks removed."""
    vs = get_vectorstore()
    removed_dense = 0
    try:
        existing = vs.get(where={"source": source}).get("ids", [])
        if existing:
            vs.delete(ids=existing)
            removed_dense = len(existing)
    except Exception:
        logger.exception("Could not delete Chroma chunks for %s", source)
    removed_sparse = get_bm25_index().delete_source(source)
    _remove_stored_file(source)
    return max(removed_dense, removed_sparse)


def stored_file_path(source: str) -> str:
    return os.path.join(settings.documents_dir, os.path.basename(source))


def _store_file(path: str, source: str) -> None:
    """Keep the original so citations can link to it (the API serves it at /documents/{source}/file)."""
    try:
        os.makedirs(settings.documents_dir, exist_ok=True)
        shutil.copyfile(path, stored_file_path(source))
    except Exception:
        logger.exception("Could not store a copy of %s for citation links", source)


def _remove_stored_file(source: str) -> None:
    try:
        os.remove(stored_file_path(source))
    except FileNotFoundError:
        pass
    except Exception:
        logger.exception("Could not remove the stored copy of %s", source)


CONTEXT_PROMPT = (
    "Here is a document excerpt and one chunk from it. In one short sentence, say what the chunk "
    "is about and where it fits in the document, naming the document's subject, so the chunk can be "
    "found by search on its own. Reply with the sentence only.\n\n<document>\n{doc}\n</document>\n\n"
    "<chunk>\n{chunk}\n</chunk>"
)


def _section(text: str, start: int, body: str = "") -> str:
    """Nearest Markdown heading above `start`, else the last heading inside the chunk
    (empty for PDFs without headings)."""
    for line in reversed(text[:start].splitlines()):
        if line.startswith("#"):
            return line.lstrip("#").strip()[:80]
    inner = [ln for ln in body.splitlines() if ln.startswith("#")]
    return inner[-1].lstrip("#").strip()[:80] if inner else ""


def _llm_context(doc_text: str, chunk: str) -> str:
    from halo.core.llm import get_llm

    try:
        out = get_llm(0.0, task="fast").invoke(CONTEXT_PROMPT.format(doc=doc_text[:6000], chunk=chunk))
        return " ".join(str(getattr(out, "content", out)).split())[:300]
    except Exception:
        logger.exception("Contextual summary failed; using the header only")
        return ""


def build_chunks(docs: List[Document], source: str, mode: Optional[str] = None,
                 parent_size: Optional[int] = None) -> List[Document]:
    """Split loaded pages into chunks with stable IDs.

    * `mode="header"` (CONTEXTUAL_CHUNKS) prefixes each chunk with its document, page and
      section, so a chunk that only says "the device" still matches a search for the product.
      `"llm"` adds a one-sentence situating summary (Anthropic's contextual retrieval).
    * `parent_size` (PARENT_CHUNK_SIZE) stores ~that many characters around the chunk as
      `metadata["parent"]`; retrieval matches the small chunk and returns the parent.
    """
    mode = (mode or settings.CONTEXTUAL_CHUNKS).lower()
    parent_size = settings.PARENT_CHUNK_SIZE if parent_size is None else parent_size
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""], add_start_index=True)

    out, seen = [], set()
    for doc in docs:
        text = doc.page_content
        for piece in splitter.split_documents([doc]):
            start = piece.metadata.pop("start_index", 0) or 0
            body = piece.page_content
            meta = dict(piece.metadata)
            if parent_size and len(text) > len(body):
                lo = max(0, start - (parent_size - len(body)) // 2)
                meta["parent"] = text[lo: lo + parent_size]
            if mode in ("header", "llm"):
                bits = [source] + ([f"p.{meta['page']}"] if meta.get("page") not in (None, 1) or source.lower().endswith(".pdf") else [])
                section = _section(text, start, body)
                if section:
                    bits.append(section)
                header = "[" + " · ".join(bits) + "]"
                if mode == "llm":
                    summary = _llm_context(text, body)
                    header += (" " + summary) if summary else ""
                meta["context"] = header
                body = f"{header}\n{body}"
            cid = chunk_id(source, meta.get("page"), len(out), body)
            if cid in seen:
                continue
            seen.add(cid)
            meta["chunk_id"] = cid
            out.append(Document(page_content=body, metadata=meta))
    return out


def ingest_file_list(file_paths: List[str], source_names: List[str] | None = None,
                     progress: Optional[Callable[..., None]] = None) -> Tuple[int, int]:
    """Ingest files into Chroma and BM25 with shared chunk IDs.

    Re-uploading a file with the same name replaces its previous chunks instead of
    duplicating them, and an identical file (same content hash) is skipped entirely
    (SKIP_UNCHANGED). `progress(event, source, info=None)` is called with "start" before
    each file and "done", "skipped" or "failed" after it (used by background jobs).
    """
    progress = progress or (lambda *a, **k: None)
    source_names = source_names or [os.path.basename(p) for p in file_paths]

    total_docs, total_chunks = 0, 0
    vs = get_vectorstore()
    bm25 = get_bm25_index()

    for path, source in zip(file_paths, source_names):
        progress("start", source)
        try:
            digest = file_hash(path)
            if settings.SKIP_UNCHANGED and bm25.source_hash(source) == digest:
                logger.info("Skipped %s: unchanged since it was indexed", source)
                progress("skipped", source, "unchanged")
                continue
            docs = load_file_with_metadata(path, source)
        except Exception as e:
            logger.exception("Failed to load %s", path)
            progress("failed", source, str(e)[:200] if isinstance(e, (RuntimeError, ValueError)) else "could not be read")
            continue

        chunks = build_chunks(docs, source)
        if not chunks:
            scan = source.lower().endswith((".pdf",) + IMAGE_EXTENSIONS)
            progress("failed", source, "no text found (a scanned file needs OCR: install Tesseract)"
                     if scan else "no text found (the file is empty)")
            continue
        for c in chunks:
            c.metadata["file_hash"] = digest
        ids = [c.metadata["chunk_id"] for c in chunks]

        delete_source(source)
        vs.add_documents(documents=chunks, ids=ids)
        bm25.add_documents(
            documents=[c.page_content for c in chunks],
            metadatas=[c.metadata for c in chunks],
            ids=ids,
        )
        _store_file(path, source)
        total_docs += len(docs)
        total_chunks += len(chunks)
        logger.info("Ingested %s: %d page(s), %d chunk(s)", source, len(docs), len(chunks))
        progress("done", source)

    return total_docs, total_chunks


def ingest_documents(source_dir: str) -> Tuple[int, int]:
    file_paths = [
        os.path.join(root, f)
        for root, _, files in os.walk(source_dir)
        for f in files
        if f.lower().endswith(SUPPORTED_EXTENSIONS)
    ]
    if not file_paths:
        logger.warning("No supported documents found in %s (%s)", source_dir, ", ".join(SUPPORTED_EXTENSIONS))
        return 0, 0
    return ingest_file_list(file_paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents into the hybrid Chroma + BM25 index")
    parser.add_argument("--dir", type=str, required=True, help="Directory containing documents")
    args = parser.parse_args()
    n_docs, n_chunks = ingest_documents(args.dir)
    print(f"Ingested {n_docs} document page(s) into {n_chunks} chunks.")
