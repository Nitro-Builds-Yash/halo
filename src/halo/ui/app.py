import html
import os
import shutil
import sys
import tempfile

import streamlit as st

# Allow `streamlit run src/halo/ui/app.py` from a checkout without `pip install -e .`
_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from halo.agents.conversation import condense_question
from halo.agents.graph import graph
from halo.agents.runner import cache_payload, cached_answer, should_cache, summarize
from halo.agents.state import initial_state
from halo.core.config import settings
from halo.core.semantic_cache import SemanticCache
from halo.core.tracing import run_config
from halo.rag.ingest import delete_source, ingest_file_list, list_sources

st.set_page_config(
    page_title="halo · verified answers from your documents",
    page_icon="◎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Same look as the web app served at "/" (src/halo/web): warm paper tones, one accent, serif headings.
st.markdown("""
<style>
:root { --accent:#b4532a; --good:#3d7a4b; --warn:#a2650f; --line:rgba(120,100,70,.22);
  --serif:"Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Charter,Georgia,serif; }
#MainMenu, footer, header [data-testid="stToolbar"] { visibility: hidden; }
.block-container { max-width: 860px; padding-top: 2.2rem; }
[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }
h1, h2, h3 { font-family: var(--serif) !important; font-weight: 500 !important; }

.halo-brand { display:flex; align-items:center; gap:10px; margin-bottom:.4rem; }
.halo-logo { width:24px; height:24px; border-radius:50%; border:3px solid var(--accent); }
.halo-name { font-family:var(--serif); font-weight:600; font-size:21px; line-height:1.1; }
.halo-tag { opacity:.6; font-size:12px; }

.halo-hero { padding:2.4rem 0 1.4rem; }
.halo-hero h1 { font-family:var(--serif); font-weight:500; font-size:2.5rem; letter-spacing:-.02em; margin:0 0 .6rem; }
.halo-hero h1 em { color:var(--accent); }
.halo-hero p { opacity:.75; max-width:540px; margin:0; font-size:16px; }

.step-log { margin:2px 0; font-size:13px; opacity:.8; }

.citation-card { border-bottom:1px solid var(--line); padding:8px 2px; }
.citation-header { font-weight:600; font-size:13px; color:var(--accent); margin-bottom:2px; }
.citation-snippet { font-family:var(--serif); font-size:14px; opacity:.8; font-style:italic; }

[data-testid="stChatInput"] textarea { font-size:15px; }
.stButton > button[kind="primary"] { background:var(--accent); border:0; }
[data-testid="stFileUploaderDropzone"] { border-radius:10px; border:1px dashed var(--line); }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- helpers

STEP_LABELS = {
    "retrieve": "<b>Searched your documents</b> (keyword + vector search, reranked)",
    "grade_documents": "<b>Kept the relevant passages</b>",
    "transform_query": "<b>Rewrote the question</b>: your documents didn't have enough",
    "web_search": "<b>Searched the web</b>",
    "generate": "<b>Wrote the answer</b> with citations",
    "increment_retry": "<b>Couldn't verify it</b>: trying again with web results",
    "graceful_fallback": "<b>Couldn't verify an answer</b>: showing the best excerpts instead",
}


def esc(value) -> str:
    """Escape text from documents, web pages or the LLM before putting it in HTML."""
    return html.escape("" if value is None else str(value))


def step(text_html: str, color: str | None = None):
    style = f' style="color: {color};"' if color else ""
    st.markdown(f'<div class="step-log"{style}>{text_html}</div>', unsafe_allow_html=True)


def render_confidence(confidence):
    if confidence is None:
        return
    conf = max(0.0, min(1.0, float(confidence)))
    col_bar, col_val = st.columns([4, 1])
    col_bar.progress(conf)
    col_val.caption(f"**Confidence:** {int(conf * 100)}%")


def render_citations(citations, expanded=False):
    if not citations:
        return
    with st.expander("Sources", expanded=expanded):
        for c in citations:
            page = c.get("page")
            st.markdown(
                f'<div class="citation-card">'
                f'<div class="citation-header">{esc(c.get("source", "Unknown"))}'
                f'{f" (page {esc(page)})" if page is not None else ""}</div>'
                f'<div class="citation-snippet">"{esc(c.get("snippet", ""))}"</div>'
                f"</div>",
                unsafe_allow_html=True,
            )


def render_trace(meta):
    with st.expander("How this answer was made", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Chunks used", meta.get("retained_chunks", 0))
        col2.metric("Web search", "Yes" if meta.get("web_search_used") else "No")
        col3.metric("Retries", meta.get("retries", 0))
        col4.metric("Verified", "Cached" if meta.get("cached") else ("No" if meta.get("fallback") else "Yes"))


def render_sentences(sentences, expanded=False):
    judged = [s for s in sentences or [] if s.get("supported") is not None]
    if not judged:
        return
    unsupported = sum(1 for s in judged if not s["supported"])
    label = (f"Evidence: {unsupported} of {len(judged)} sentences couldn't be matched to a source"
             if unsupported else f"Evidence: all {len(judged)} sentences are backed by a source")
    with st.expander(label, expanded=expanded and unsupported > 0):
        for s in sentences:
            if s.get("supported") is None:
                continue
            mark = "✓" if s["supported"] else "**!**"
            st.markdown(f"{mark} **{s['text']}**")
            for src in s.get("sources", []):
                page = f", page {src['page']}" if src.get("page") is not None else ""
                st.caption(f"{src.get('source')}{page}: “{src.get('snippet', '')}”")
            if not s["supported"]:
                st.caption("No passage in the sources supports this sentence.")


def render_answer(msg, expanded_citations=False):
    if msg.get("fallback"):
        st.warning("Partial answer: this could not be fully verified against the sources.")
    st.markdown(msg["content"])
    render_confidence(msg.get("confidence"))
    render_citations(msg.get("citations"), expanded=expanded_citations)
    render_sentences(msg.get("sentences"), expanded=expanded_citations)
    if "meta" in msg:
        render_trace(msg["meta"])


def run_pipeline(question: str, history: list | None = None) -> dict:
    """Run the graph with live step updates; returns the summarized result."""
    standalone = condense_question(question, history)
    if standalone != question:
        step(f"<b>Read your follow-up as</b>: <i>{esc(standalone)}</i>")
    cache = SemanticCache.get_instance()
    hit = cached_answer(question, cache, standalone)
    if hit:
        step(f"<b>Answered before</b>: reused a checked answer (similarity {esc(hit['cached_similarity'])})")
        return hit

    final_state = initial_state(standalone)
    for output in graph.stream(final_state, config=run_config("ui")):
        for node, update in output.items():
            update = update or {}
            if node == "decompose_query":
                subs = update.get("sub_questions", [])
                step(f"<b>Split into {len(subs)} questions</b>: <i>{esc('; '.join(subs))}</i>")
            elif node == "reflect":
                step(f"<b>Checked the answer</b>: {esc(update.get('verdict', ''))}",
                     None if update.get("verdict") == "useful" else "#a2650f")
            elif node in STEP_LABELS:
                step(STEP_LABELS[node], "#a2650f" if node == "increment_retry" else None)
            final_state.update(update)

    result = summarize(question, final_state, standalone)
    if should_cache(result):
        cache.store(standalone, cache_payload(final_state))
    return result


def ingest_uploads(files):
    temp_dir = tempfile.mkdtemp(prefix="halo_st_")
    try:
        paths, names = [], []
        for i, f in enumerate(files):
            name = os.path.basename(f.name.replace("\\", "/"))
            path = os.path.join(temp_dir, f"{i}_{name}")
            with open(path, "wb") as out:
                out.write(f.getbuffer())
            paths.append(path)
            names.append(name)
        n_docs, n_chunks = ingest_file_list(paths, names)
        SemanticCache.get_instance().clear()
        return n_docs, n_chunks
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.markdown('''<div class="halo-brand"><span class="halo-logo"></span>
        <div><div class="halo-name">halo</div><div class="halo-tag">answers with receipts</div></div></div>''',
                unsafe_allow_html=True)
    st.caption("Prefer a browser app? Run `halo serve` and open http://localhost:8000")
    st.markdown("#### Documents")
    uploaded_files = st.file_uploader("Upload files (PDF, TXT, MD)", type=["pdf", "txt", "md"],
                                      accept_multiple_files=True)
    if st.button("Add to index", type="primary", use_container_width=True):
        if not uploaded_files:
            st.warning("Please select at least one document first.")
        else:
            with st.spinner("Embedding and indexing (Chroma + BM25)..."):
                try:
                    n_docs, n_chunks = ingest_uploads(uploaded_files)
                    st.success(f"Indexed {n_docs} page(s) as {n_chunks} chunks.")
                except Exception as e:
                    st.error(f"Couldn't index those files: {e}")

    sources = list_sources()
    if sources:
        st.caption(f"{len(sources)} document(s) indexed")
        for doc in sources:
            col_name, col_del = st.columns([5, 1])
            col_name.markdown(esc(doc["source"]))
            col_name.caption(f"{doc['chunks']} chunks")
            if col_del.button("✕", key=f"del_{doc['source']}", help=f"Remove {doc['source']} from the index"):
                delete_source(doc["source"])
                SemanticCache.get_instance().clear()
                st.rerun()
    else:
        st.caption("No documents indexed yet.")

    st.divider()
    with st.expander("Pipeline settings"):
        from halo.rag.bm25 import backend_name

        st.caption(f"**Model** `{settings.LLM_MODEL}`  \n"
                   f"**Embeddings** `{settings.EMBEDDING_MODEL}`  \n"
                   f"**Keyword search** `{backend_name()}`  \n"
                   f"**Top-K chunks** `{settings.TOP_K_RETRIEVE}`  \n"
                   f"**Retries / web rewrites** `{settings.MAX_REGENERATIONS}` / `{settings.MAX_REWRITES}`")
    if not settings.llm_configured:
        st.error("Set OPENAI_API_KEY (or LLM_BASE_URL for a local model) in .env")

    if st.button("New conversation", type="primary", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ---------------------------------------------------------------- chat

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.markdown('''<div class="halo-hero"><h1>Ask your documents <em>anything</em>.</h1>
        <p>Each answer points to the page it came from. If halo can't find support for a sentence,
        it says so instead of guessing.</p></div>''', unsafe_allow_html=True)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_answer(msg)
        else:
            st.markdown(msg["content"])

user_query = st.chat_input("What would you like to know?")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        status_box = st.status("Working on it...", expanded=True)
        try:
            with status_box:
                history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]
                result = run_pipeline(user_query, history)
            status_box.update(label="Done", state="complete", expanded=False)
        except Exception as e:
            status_box.update(label="Something went wrong", state="error", expanded=True)
            st.error(f"The question could not be processed: {e}")
            st.stop()

        msg = {
            "role": "assistant",
            "content": result["generation"] or "No answer produced.",
            "confidence": result["confidence"],
            "citations": result["citations"],
            "sentences": result.get("sentences", []),
            "fallback": result["is_fallback"],
            "meta": {
                "retained_chunks": len(result["documents"]),
                "web_search_used": result["web_search_used"],
                "retries": result["retry_count"],
                "fallback": result["is_fallback"],
                "cached": result["cached"],
            },
        }
        render_answer(msg, expanded_citations=True)
        st.session_state.messages.append(msg)
