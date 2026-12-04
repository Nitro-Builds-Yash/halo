"""halo as an MCP server (Model Context Protocol, stdio transport).

Lets Claude Desktop, Claude Code, Cursor and other MCP clients use your indexed documents
as tools. No extra dependency: JSON-RPC 2.0 messages, one per line, on stdin/stdout.

Tools
-----
* ``ask(question)``              full corrective-RAG answer, verified, with citations
* ``search(query, top_k=5)``     hybrid retrieval only (fast, no LLM), raw passages
* ``list_documents()``           indexed documents with chunk and page counts

Run with ``halo mcp``. Claude Desktop config::

    {"mcpServers": {"halo": {"command": "halo", "args": ["mcp"]}}}
"""
import json
import sys
from typing import Any, Callable, Dict, Optional, TextIO

from halo import __version__

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")

TOOLS = [
    {
        "name": "ask",
        "description": ("Answer a question from the user's indexed documents with halo's corrective-RAG "
                        "pipeline. Returns a verified answer, a confidence score and citations "
                        "(source file and page). Use for questions about the user's documents."),
        "inputSchema": {"type": "object", "properties": {
            "question": {"type": "string", "description": "The question to answer"}},
            "required": ["question"]},
    },
    {
        "name": "search",
        "description": ("Hybrid (semantic + keyword) search over the indexed documents, reranked. Returns "
                        "the most relevant passages with source and page. Fast; no answer is generated."),
        "inputSchema": {"type": "object", "properties": {
            "query": {"type": "string"},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5}},
            "required": ["query"]},
    },
    {
        "name": "list_documents",
        "description": "List the documents in halo's index with their chunk and page counts.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _tool_ask(args: Dict[str, Any]) -> str:
    from halo.agents.runner import run_query

    question = str(args.get("question", "")).strip()
    if not question:
        raise ValueError("question is required")
    r = run_query(question, entrypoint="mcp")
    lines = [r.get("generation", "").strip() or "No answer produced.", "",
             f"Confidence: {round(float(r.get('confidence') or 0) * 100)}%"
             + (" (partial, not verified)" if r.get("is_fallback") else "")]
    cites = r.get("citations") or []
    if cites:
        lines.append("Sources:")
        for c in cites:
            page = f", p.{c['page']}" if c.get("page") is not None else ""
            lines.append(f"- {c.get('source', 'unknown')}{page}")
    return "\n".join(lines)


def _tool_search(args: Dict[str, Any]) -> str:
    from halo.rag.vectorstore import get_hybrid_retriever

    query = str(args.get("query", "")).strip()
    if not query:
        raise ValueError("query is required")
    top_k = max(1, min(int(args.get("top_k") or 5), 20))
    hits = get_hybrid_retriever().retrieve(query, top_k=top_k)
    if not hits:
        return "No matching passages. Is anything indexed? (halo ingest ./docs)"
    out = []
    for i, h in enumerate(hits, 1):
        m = h.get("metadata") or {}
        page = f", p.{m['page']}" if m.get("page") is not None else ""
        out.append(f"[{i}] {m.get('source', 'unknown')}{page}\n{h['content'].strip()}")
    return "\n\n".join(out)


def _tool_list(_args: Dict[str, Any]) -> str:
    from halo.rag.ingest import list_sources

    docs = list_sources()
    if not docs:
        return "No documents indexed yet."
    return "\n".join(f"- {d['source']}: {d['chunks']} chunks, {d['pages']} page(s)" for d in docs)


HANDLERS: Dict[str, Callable[[Dict[str, Any]], str]] = {
    "ask": _tool_ask, "search": _tool_search, "list_documents": _tool_list}


def handle(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Handle one JSON-RPC message. Returns the response, or None for notifications."""
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:  # notification (e.g. notifications/initialized)
        return None

    def ok(result):
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def err(code, message):
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}

    params = msg.get("params") or {}
    if method == "initialize":
        asked = params.get("protocolVersion")
        return ok({"protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0],
                   "capabilities": {"tools": {"listChanged": False}},
                   "serverInfo": {"name": "halo", "version": __version__},
                   "instructions": "Use `ask` for answers grounded in the user's documents, `search` for raw passages."})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": TOOLS})
    if method == "tools/call":
        name = params.get("name")
        if name not in HANDLERS:
            return err(-32602, f"Unknown tool: {name}")
        try:
            text = HANDLERS[name](params.get("arguments") or {})
            return ok({"content": [{"type": "text", "text": text}], "isError": False})
        except Exception as e:  # tool errors are results, so the model can see and react
            return ok({"content": [{"type": "text", "text": f"Error: {type(e).__name__}: {e}"}], "isError": True})
    return err(-32601, f"Method not found: {method}")


def serve(stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        else:
            resp = handle(msg) if isinstance(msg, dict) else {
                "jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}}
        if resp is not None:
            stdout.write(json.dumps(resp) + "\n")
            stdout.flush()


def main() -> None:
    import logging

    logging.basicConfig(stream=sys.stderr)  # stdout is the protocol channel: logs must not go there
    serve()


if __name__ == "__main__":
    main()
