"""The `halo` command.

    halo                      interactive chat (same as `halo chat`)
    halo ask "question"       answer one question and exit
    halo ingest ./data a.pdf  index files or folders (.pdf, .txt, .md)
    halo docs                 list indexed documents
    halo docs rm policy.pdf   remove a document from the index
    halo serve                start the FastAPI server
    halo ui                   start the Streamlit app
"""
import argparse
import json
import os
import subprocess
import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from halo import __version__
from halo.core.config import settings

console = Console()

STEPS = {
    "retrieve": "🔍 [yellow]Hybrid retrieval[/yellow] [dim]Chroma + BM25 → RRF → cross-encoder[/dim]",
    "grade_documents": "⚖️  [magenta]Relevance gate[/magenta] [dim]per-chunk scores + batched LLM grading[/dim]",
    "transform_query": "🔄 [blue]Query rewrite[/blue] [dim]local context insufficient[/dim]",
    "web_search": "🌐 [cyan]Web search[/cyan]",
    "generate": "✍️  [green]Answer synthesis[/green] [dim]citations + confidence[/dim]",
    "increment_retry": "⚠️  [red]Not verified[/red] [dim]retrying with web context[/dim]",
    "graceful_fallback": "🛟 [yellow]Fallback[/yellow] [dim]best excerpts with a disclaimer[/dim]",
}


# ---------------------------------------------------------------- chat / ask

def _print_step(node: str, update: dict):
    if node == "decompose_query":
        subs = update.get("sub_questions", [])
        console.print(f"🧩 [blue]Query plan[/blue] [dim]{escape('; '.join(subs))}[/dim]")
    elif node == "multi_hop":
        for hop in update.get("hops") or []:
            console.print(f"🧭 [magenta]Follow-up search[/magenta] [dim]{escape(hop['query'])} → {hop['new_chunks']} new[/dim]")
    elif node == "reflect":
        verdict = update.get("verdict", "")
        color = "green" if verdict == "useful" else "yellow"
        console.print(f"🧪 [{color}]Verification: {escape(verdict)}[/{color}]")
    elif node in STEPS:
        console.print(STEPS[node])


def _run(question: str, history: list | None = None) -> dict:
    from halo.agents.conversation import condense_question
    from halo.agents.graph import graph
    from halo.agents.runner import budget_stopped, cache_payload, cached_answer, finish, should_cache, summarize
    from halo.agents.state import initial_state
    from halo.core import usage
    from halo.core.semantic_cache import SemanticCache
    from halo.core.tracing import run_config

    with usage.track() as tracker:
        standalone = question
        try:
            standalone = condense_question(question, history)
            if standalone != question:
                console.print(f"💬 [blue]Follow-up understood as[/blue] [dim]{escape(standalone)}[/dim]")
            cache = SemanticCache.get_instance()
            hit = cached_answer(question, cache, standalone)
            if hit:
                console.print(f"⚡ [green]Semantic cache hit[/green] [dim](similarity {hit['cached_similarity']})[/dim]")
                return finish(hit, tracker, "cli")

            state = initial_state(standalone)
            with console.status("[bold green]Thinking...", spinner="dots"):
                for output in graph.stream(state, config=run_config("cli")):
                    for node, update in output.items():
                        _print_step(node, update or {})
                        state.update(update or {})
        except usage.BudgetExceeded as exc:
            return finish(budget_stopped(question, standalone, exc), tracker, "cli")
        result = summarize(question, state, standalone)
        if should_cache(result):
            cache.store(standalone, cache_payload(state))
        return finish(result, tracker, "cli")


def _bar(confidence: float) -> str:
    c = max(0.0, min(1.0, confidence))
    color = "green" if c >= 0.8 else "yellow" if c >= 0.5 else "red"
    filled = round(c * 20)
    return f"[{color}]{'█' * filled}[/{color}][dim]{'░' * (20 - filled)}[/dim] {int(c * 100)}%"


def _print_result(result: dict):
    fallback = result["is_fallback"]
    head = "[yellow]◆ Partial answer · not verified[/yellow]" if fallback else "[green]◆ Verified answer[/green]"
    if result.get("cached"):
        head += " [cyan]· cached[/cyan]"
    console.print()
    console.print(Panel(
        Markdown(result["generation"] or "No answer produced."),
        title=f"[bold]{head}[/bold]", title_align="left",
        subtitle=_bar(result["confidence"]), subtitle_align="right",
        border_style="yellow" if fallback else "green", padding=(1, 2),
    ))

    sentences = [s for s in result.get("sentences", []) if s.get("supported") is not None]
    if sentences:
        bad = sum(1 for s in sentences if not s["supported"])
        summary = (f"[yellow]{bad} of {len(sentences)} sentences not found in the sources[/yellow]" if bad
                   else "[green]every sentence supported by the sources[/green]")
        console.print(f"  [bold]Evidence[/bold]  {summary}")
        for s in sentences:
            mark = "[green]✓[/green]" if s["supported"] else "[yellow]![/yellow]"
            console.print(f"  {mark} {escape(s['text'])}")
            src = (s.get("sources") or [None])[0]
            if src:
                page = f" p.{src['page']}" if src.get("page") is not None else ""
                console.print(f"    [dim]{escape(str(src['source']))}{page}: “{escape(str(src.get('snippet', '')))}”[/dim]")
        console.print()

    if result["citations"]:
        table = Table(box=None, show_header=True, header_style="bold magenta", pad_edge=False, padding=(0, 2))
        table.add_column("#", style="magenta", justify="right")
        table.add_column("Source", style="cyan")
        table.add_column("Page", justify="center")
        table.add_column("Quote", style="dim", overflow="fold")
        for i, c in enumerate(result["citations"], 1):
            table.add_row(str(i), escape(str(c.get("source"))), str(c.get("page") or "–"), escape(str(c.get("snippet", ""))))
        console.print(table)

    flags = result.get("security_flags") or []
    if flags:
        console.print(f"  [red]🛡 {len(flags)} possible prompt-injection instruction(s) in the sources were neutralized[/red]")
        for f in flags[:3]:
            console.print(f"    [dim]{escape(str(f.get('source')))}: {escape(f.get('rule', ''))} · “{escape(f.get('excerpt', ''))[:90]}”[/dim]")
    u = result.get("usage") or {}
    meta = [
        f"{len(result['documents'])} chunks",
        "web search" if result["web_search_used"] else "local docs only",
        f"{result['retry_count']} retries",
        settings.LLM_MODEL,
    ]
    if u:
        meta.append(f"{u.get('llm_calls', 0)} LLM calls · {u.get('input_tokens', 0) + u.get('output_tokens', 0):,} tokens"
                    f" · ~${u.get('cost_usd', 0):.4f} · {u.get('latency_ms', 0) / 1000:.1f}s")
    console.print(f"  [dim]{' · '.join(meta)}[/dim]\n")


def _ask(question: str, history: list | None = None) -> dict | None:
    try:
        result = _run(question, history)
    except Exception as e:  # keep the chat loop alive
        console.print(f"[bold red]Error:[/bold red] {escape(str(e))}")
        return None
    _print_result(result)
    return result


def _warn_if_unconfigured():
    if not settings.llm_configured:
        console.print("[bold red]Warning:[/bold red] set OPENAI_API_KEY (or LLM_BASE_URL for a local model) in .env\n")


def cmd_chat(_args):
    console.print()
    console.print(f"  [bold magenta]◎[/bold magenta] [bold]halo[/bold] [dim]v{__version__} · {_backend()}[/dim]")
    console.print("  [dim]Answers from your documents, every sentence checked against its source.[/dim]")
    console.print("  [dim]Follow-ups work · [/dim][cyan]new[/cyan][dim] resets · [/dim][cyan]exit[/cyan][dim] quits[/dim]\n")
    _warn_if_unconfigured()
    history: list = []
    while True:
        try:
            question = console.input("[bold cyan]halo ›[/bold cyan] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Bye.[/dim]")
            return
        if question.lower() in {"exit", "quit", "q"}:
            console.print("[dim]Bye.[/dim]")
            return
        if question.lower() in {"new", "reset", "clear"}:
            history = []
            console.print("[dim]Started a new conversation.[/dim]")
            continue
        if question:
            result = _ask(question, history)
            if result:
                history += [{"role": "user", "content": question},
                            {"role": "assistant", "content": result["generation"]}]


def cmd_ask(args):
    _warn_if_unconfigured()
    _ask(" ".join(args.question))


# ---------------------------------------------------------------- documents

def cmd_ingest(args):
    from halo.core.semantic_cache import SemanticCache
    from halo.rag.ingest import SUPPORTED_EXTENSIONS, ingest_file_list

    files = []
    for path in args.paths:
        if os.path.isdir(path):
            for root, _, names in os.walk(path):
                files += [os.path.join(root, n) for n in names if n.lower().endswith(SUPPORTED_EXTENSIONS)]
        elif os.path.isfile(path):
            files.append(path)
        else:
            console.print(f"[red]Not found:[/red] {escape(path)}")
    if not files:
        console.print(f"[yellow]No supported files ({', '.join(SUPPORTED_EXTENSIONS)}) to ingest.[/yellow]")
        sys.exit(1)

    with console.status(f"Indexing {len(files)} file(s)...", spinner="dots"):
        n_docs, n_chunks = ingest_file_list(files)
    SemanticCache.get_instance().clear()
    console.print(f"✅ Indexed [bold]{n_docs}[/bold] page(s) into [bold]{n_chunks}[/bold] chunks.")


def cmd_docs(args):
    from halo.rag.ingest import delete_source, list_sources

    if args.action == "rm":
        if not args.name:
            console.print("[red]Usage:[/red] halo docs rm <filename>")
            sys.exit(2)
        from halo.core.semantic_cache import SemanticCache

        removed = delete_source(args.name)
        if not removed:
            console.print(f"[yellow]No indexed document named {escape(args.name)!r}[/yellow]")
            sys.exit(1)
        SemanticCache.get_instance().clear()
        console.print(f"🗑️  Removed {escape(args.name)} ({removed} chunks)")
        return

    docs = list_sources()
    if not docs:
        console.print("[dim]No documents indexed yet. Try: halo ingest ./data[/dim]")
        return
    table = Table(title="Indexed documents", header_style="bold cyan")
    table.add_column("Source", style="cyan")
    table.add_column("Chunks", justify="right")
    table.add_column("Pages", justify="right")
    for d in docs:
        table.add_row(escape(d["source"]), str(d["chunks"]), str(d["pages"]))
    console.print(table)


def cmd_feedback(args):
    from halo.core import feedback

    if args.export:
        rows = feedback.export_eval_rows(include_up=args.include_up)
        with open(args.export, "w", encoding="utf-8") as f:
            f.write("// From user feedback. Fill in each empty \"reference\" with the correct answer.\n")
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        console.print(f"Wrote {len(rows)} question(s) to {escape(args.export)}")
        return
    s = feedback.summary()
    if not s["total"]:
        console.print("[dim]No feedback yet. Rate answers with 👍/👎 in the web app.[/dim]")
        return
    pct = f"{s['satisfaction'] * 100:.0f}%" if s["satisfaction"] is not None else "n/a"
    console.print(f"👍 {s['up']}  👎 {s['down']}  satisfaction [bold]{pct}[/bold] ({s['total']} ratings)")
    for r in s["recent_down"]:
        console.print(f"  👎 {escape(r['question'] or '')}" + (f" [dim]({escape(r['comment'])})[/dim]" if r.get("comment") else ""))


# ---------------------------------------------------------------- servers

def cmd_mcp(_args):
    from halo.api.mcp import main as mcp_main

    mcp_main()


def cmd_serve(args):
    import uvicorn

    uvicorn.run("halo.api.server:app", host=args.host, port=args.port, reload=args.reload)


def cmd_ui(args):
    app = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui", "app.py")
    cmd = [sys.executable, "-m", "streamlit", "run", app, "--server.port", str(args.port),
           # Same palette as the web app; overridden by any .streamlit/config.toml you add.
           "--theme.base", "light", "--theme.primaryColor", "#b4532a",
           "--theme.backgroundColor", "#f6f3ec", "--theme.secondaryBackgroundColor", "#efebe1",
           "--theme.textColor", "#1f1c17"]
    sys.exit(subprocess.call(cmd))


# ---------------------------------------------------------------- entry point

def _backend() -> str:
    from halo.rag.bm25 import backend_name

    return backend_name()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="halo", description="Corrective RAG with verified, cited answers.")
    parser.add_argument("--version", action="version", version=f"halo {__version__} · keyword search: {_backend()}")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("chat", help="interactive chat (default)").set_defaults(func=cmd_chat)

    p = sub.add_parser("ask", help="answer one question and exit")
    p.add_argument("question", nargs="+")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("ingest", help="index files or folders (.pdf, .txt, .md, images)")
    p.add_argument("paths", nargs="+")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("docs", help="list indexed documents, or remove one with `docs rm NAME`")
    p.add_argument("action", nargs="?", choices=["list", "rm"], default="list")
    p.add_argument("name", nargs="?")
    p.set_defaults(func=cmd_docs)

    p = sub.add_parser("serve", help="start the FastAPI server")
    p.add_argument("--host", default=settings.HOST)
    p.add_argument("--port", type=int, default=settings.PORT)
    p.add_argument("--reload", action="store_true")
    p.set_defaults(func=cmd_serve)

    sub.add_parser("mcp", help="run as an MCP server on stdio (Claude Desktop, Cursor, ...)").set_defaults(func=cmd_mcp)

    p = sub.add_parser("feedback", help="show answer ratings, or export thumbs-down as eval questions")
    p.add_argument("--export", metavar="FILE", help="write eval rows (JSONL) for evals/run_eval.py")
    p.add_argument("--include-up", action="store_true", help="also export thumbs-up answers as references")
    p.set_defaults(func=cmd_feedback)

    p = sub.add_parser("ui", help="start the Streamlit app")
    p.add_argument("--port", type=int, default=8501)
    p.set_defaults(func=cmd_ui)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    (getattr(args, "func", None) or cmd_chat)(args)


if __name__ == "__main__":
    main()
