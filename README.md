# halo

[![CI](https://github.com/Nitro-Builds-Yash/halo/actions/workflows/ci.yml/badge.svg)](https://github.com/Nitro-Builds-Yash/halo/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Nitro-Builds-Yash/halo?label=release)](https://github.com/Nitro-Builds-Yash/halo/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](./LICENSE)

halo answers questions about your documents and tells you where every sentence of the answer came from. If it can't find support for something, it says so instead of making it up.

I built it because most RAG demos I tried would answer confidently even when the retrieved text didn't contain the answer. halo checks its own work: each answer is verified against the sources before you see it, unsupported sentences are flagged, and when your documents don't have the answer it searches the web or admits it doesn't know.

**[Try the live demo](https://nitro-builds-yash.github.io/halo/)** (sample documents, no setup).

![The halo web app showing an answer with numbered citations, the evidence for each sentence, one sentence flagged as unsupported, and a blocked prompt injection](./docs/assets/web-app.png)

## What it does

- **Finds the right passages.** Keyword search (BM25) and vector search (Chroma) run together and are merged, then a cross-encoder reranks them. Each chunk is indexed with its file name and section, so a passage that only says "the device" still turns up when you ask about the product by name.
- **Only answers from what it found.** A relevance gate throws out weak passages before the model sees them. If nothing relevant is left, halo rewrites the question and searches the web.
- **Checks the answer.** Every sentence is matched to the passage that supports it. Sentences with no support are underlined and lower the confidence score. If the whole answer can't be verified, you get the best excerpts and a plain warning instead.
- **Handles real documents.** PDFs (including tables and scanned pages via OCR), text, Markdown and images. Charts can be described by a vision model so their numbers become searchable.
- **Remembers the conversation.** Follow-up questions like "what about international orders?" are rewritten into full questions before searching.
- **Guards against prompt injection.** Text inside your documents that tries to give the model instructions is removed before answering, and the answer tells you what was blocked.
- **Shows what it cost.** Every answer reports how many LLM calls it made, tokens used, estimated cost and time taken.

## Quick start

You need Python 3.11+ and an OpenAI key (or a local model through Ollama, see below).

```bash
git clone https://github.com/Nitro-Builds-Yash/halo && cd halo
pip install -e ".[ui]"
cp .env.example .env          # put your OPENAI_API_KEY in here

halo ingest ./my-docs         # index a folder of PDFs, text, Markdown or images
halo serve                    # open http://localhost:8000
```

Or just run `halo` for a chat in the terminal.

Optional extras:

- `pip install -e ".[ui,rerank]"` adds the cross-encoder reranker (pulls in torch).
- `pip install ./crates/halo-native` adds the Rust speed-ups (needs [Rust](https://rustup.rs) and `pip install maturin`).
- Install [Tesseract](https://github.com/tesseract-ocr/tesseract) to read scanned PDFs and photos.

### With Docker

```bash
docker run -p 8000:8000 -e OPENAI_API_KEY=sk-... -v halo-data:/data ghcr.io/nitro-builds-yash/halo:latest
```

Or build it yourself: `docker compose -f deploy/docker-compose.yml up --build`. That starts the web app on port 8000, the API docs at `/docs` and the Streamlit app on port 8501.

### Fully local with Ollama

```bash
ollama pull llama3.1 && ollama pull nomic-embed-text
```

```dotenv
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=llama3.1
EMBEDDING_MODEL=nomic-embed-text
```

Small local models are worse at structured output, so expect more "couldn't verify" answers than with OpenAI's models. Re-index your documents after switching embedding models.

### Deploy to Render

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Nitro-Builds-Yash/halo)

The `render.yaml` blueprint sets up the API with a 1 GB disk for the index. It needs the Starter plan, because free instances don't have persistent disks.

## How it works

![Pipeline: question, cache, query plan, hybrid search, relevance gate, generate, verify, answer](./docs/assets/pipeline.svg)

The pipeline is a LangGraph state machine:

1. **Cache.** If a nearly identical question was already answered and verified, that answer is returned straight away.
2. **Plan.** Comparisons and multi-part questions are split into up to three smaller questions.
3. **Search.** Each one runs through hybrid search, then reranking.
4. **Gate.** Passages the reranker is sure about are kept, clearly irrelevant ones are dropped, and only the uncertain middle is sent to the LLM to grade (in one batched call).
5. **Answer.** The model writes an answer using only the kept passages.
6. **Match sentences to evidence.** Each sentence is checked against the passage it cites. The check compares actual text, so a wrong number ("60 days" when the source says 30) gets caught.
7. **Verify.** One check asks whether every claim is supported, another whether the question was actually answered. If either fails, halo rewrites the query, adds web results and tries once more. After that it stops and gives you the excerpts with a warning, rather than looping.

For multi-step questions ("who leads the team that built X, and when did they join?") a planner can run a few follow-up searches for missing facts before answering.

## Using it

**Web app.** `halo serve` serves it at http://localhost:8000. Upload documents, ask questions, hover over a sentence to see its source, click a citation to open the PDF at that page, and rate answers. Recent conversations are kept in your browser. It has light and dark themes.

**Command line.**

| Command | What it does |
| --- | --- |
| `halo` | Chat in the terminal, with follow-ups (`new` starts over) |
| `halo ask "question"` | Answer one question and exit |
| `halo ingest ./docs a.pdf` | Index files or folders. Changed files are replaced, unchanged ones are skipped |
| `halo docs`, `halo docs rm a.pdf` | List indexed documents, or remove one |
| `halo serve` | Start the API and web app |
| `halo ui` | Start the Streamlit app |
| `halo mcp` | Run as an MCP server (below) |
| `halo feedback --export FILE` | Turn thumbs-down answers into eval questions |

**From Claude, Cursor and other AI tools.** `halo mcp` exposes three tools over MCP: `ask` (a checked answer with citations), `search` (raw passages) and `list_documents`. In Claude Desktop, add this to `claude_desktop_config.json`:

```json
{ "mcpServers": { "halo": { "command": "halo", "args": ["mcp"] } } }
```

For Claude Code: `claude mcp add halo -- halo mcp`.

**haloctl.** A small native client written in Rust: `cargo install --path crates/halo-cli`, then `haloctl ask "..."`, `haloctl chat`, `haloctl upload a.pdf`.

## API

| Method | Endpoint | |
| --- | --- | --- |
| `POST` | `/api/v1/query` | Answer a question. Pass `history` for follow-ups |
| `POST` | `/api/v1/chat/stream` | Same, as Server-Sent Events with one event per pipeline step |
| `POST` | `/api/v1/documents/upload` | Upload files. Add `?background=true` to get a job id back immediately |
| `GET` | `/api/v1/jobs/{id}` | Progress of a background upload |
| `GET` | `/api/v1/documents` | List indexed documents |
| `GET` | `/api/v1/documents/{source}/file` | The original file (citation links point here) |
| `DELETE` | `/api/v1/documents/{source}` | Remove a document |
| `POST` / `GET` | `/api/v1/feedback` | Rate an answer / see ratings |
| `GET` | `/health`, `/metrics` | Status, and Prometheus metrics |

```bash
curl -s localhost:8000/api/v1/query -H "Content-Type: application/json" \
  -d '{"question": "What is the refund window?"}'
```

<details>
<summary>Example response</summary>

```json
{
  "question": "What about international orders?",
  "standalone_question": "What is the refund window for international orders?",
  "generation": "International orders can be returned within 45 days of delivery.",
  "confidence": 0.9,
  "citations": [{ "source": "policy.pdf", "page": 5, "url": "/api/v1/documents/policy.pdf/file#page=5" }],
  "sentences": [{ "text": "International orders can be returned within 45 days of delivery.", "supported": true }],
  "verdict": "useful",
  "web_search_used": false,
  "is_fallback": false,
  "usage": { "llm_calls": 6, "input_tokens": 9412, "output_tokens": 611, "cost_usd": 0.00178 }
}
```
</details>

Set `API_KEY` in `.env` to require an `X-API-Key` header. Interactive docs are at `/docs`.

## Configuration

Everything is set in `.env`. [`.env.example`](./.env.example) lists every option with a comment. The ones you'll most likely touch:

| Setting | Default | |
| --- | --- | --- |
| `OPENAI_API_KEY` | | Not needed if you use `LLM_BASE_URL` |
| `LLM_MODEL`, `EMBEDDING_MODEL` | `gpt-6-luna`, `text-embedding-3-small` | |
| `REASONING_EFFORT` | `none` | For OpenAI reasoning models; `low` to `high` think longer and cost more |
| `LLM_BASE_URL` | | Any OpenAI-compatible server (Ollama, vLLM, LM Studio) |
| `FAST_LLM_MODEL` | | A cheaper model for the small steps (grading, rewriting) |
| `FALLBACK_LLM_MODEL` | | Used if the main model errors or is rate-limited |
| `MAX_COST_PER_QUERY_USD` | | Stop a question once it has spent this much |
| `TAVILY_API_KEY` | | Better web search (falls back to DuckDuckGo) |
| `CONTEXTUAL_CHUNKS` | `header` | `llm` adds a one-line summary to each chunk (costs tokens), `off` disables |
| `VISION_MODEL` | | Describe charts and figures, e.g. `gpt-6-luna` or `llava` |
| `OCR`, `EXTRACT_TABLES` | `auto`, `true` | Scanned pages and PDF tables |
| `INJECTION_GUARD` | `sanitize` | `flag` only reports, `off` disables |
| `LANGSMITH_TRACING` | `false` | Trace every step in LangSmith |

## Measuring it

I didn't want to just claim retrieval got better, so there's a small benchmark that runs on every pull request without an API key. It indexes the sample documents in `evals/data/corpus/` and checks whether the passage with the answer lands in the top 3:

| | Found in top 3 | MRR |
| --- | --- | --- |
| Plain chunks | 0.88 | 0.78 |
| Chunks with file and section headers (default) | **1.00** | **0.93** |

CI fails if the hit rate drops below 0.9. Run it with `python -m evals.retrieval_eval`, or point it at your own files with `--corpus ./docs --dataset questions.jsonl`.

For answer quality there's a RAGAS harness that compares halo against a plain RAG baseline on your own questions (faithfulness, relevancy, context precision and recall):

```bash
pip install -e ".[eval]"
python -m evals.run_eval --dataset evals/dataset.jsonl
```

Thumbs-down ratings from the web app can be exported as new eval questions with `halo feedback --export`, so real failures turn into tests.

## The Rust parts

The keyword index, tokenizer, evidence scoring and rank fusion also exist as a Rust extension (`crates/halo-native`, built with PyO3). halo uses it when it's installed and falls back to the same logic in Python when it isn't. CI checks that both give identical results.

On a 20,000-document benchmark in CI, keyword queries take 0.43 ms with Rust and 26 ms with Python's `rank-bm25`, about 60 times faster. Set `HALO_NATIVE=0` to force the Python version.

## Project layout

```text
src/halo/
  agents/     the LangGraph pipeline and its nodes
  rag/        loading files, chunking, indexes, search, reranking
  api/        FastAPI server and the MCP server
  web/        the web app (plain HTML, CSS and JS, no build step)
  ui/         Streamlit app
  core/       settings, model clients, cache, guard, usage, metrics
  tools/      web search
  cli.py      the `halo` command
crates/       Rust: halo-native (Python extension) and halo-cli (haloctl)
tests/        pytest suite, one folder per part of src/halo (LLMs and search mocked)
evals/        retrieval benchmark, RAGAS harness, Rust vs Python benchmark; data/ holds
              the sample documents and questions
deploy/       Dockerfile and docker-compose.yml
docs/         images, the demo site build, interview notes
```

## Development

```bash
pip install -e ".[dev]"
pytest          # no API keys needed
ruff check .
```

Changes go into `main` through pull requests, and CI has to pass first: tests, the retrieval benchmark, the Rust build and a Docker smoke test. Releases are listed on the [Releases page](https://github.com/Nitro-Builds-Yash/halo/releases), with notes in [CHANGELOG.md](./CHANGELOG.md).

Things I'd still like to do: publish RAGAS results on a public dataset, and try a proper knowledge graph for multi-hop questions.

## License

MIT. Built by [Athota Yashwanth](https://github.com/Nitro-Builds-Yash).
