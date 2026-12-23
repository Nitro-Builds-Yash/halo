# Changelog

Each version's section is used as its GitHub release notes.

## [2.9.4] - 2026-12-23

### Changed
- Replaced yanked Rust crates (serde 1.0.229, pin-project-lite 0.2.18); `cargo audit` is clean.
- Removed the generated interview notes from `docs/`.
- Plain section comments instead of decorative banners; shorter changelog.

## [2.9.3] - 2026-12-23

### Changed
- CI also runs the tests on Python 3.13 (the Docker image's version).
- Package metadata: supported Python versions, author, keywords, classifiers.

## [2.9.2] - 2026-12-23

### Fixed
- Uploads that index nothing returned `status: success`. Status is now `success`, `partial` or `failed`.
- Web app counted skipped and failed files as indexed after a background upload.
- Empty text files were reported as needing OCR.
- Chroma logged a "relevance scores must be between 0 and 1" warning on every query. Dense search now uses raw distances (ranking unchanged).
- Upload box didn't accept `.bmp`, which the server supports.
- `/health` feature list was out of date; two settings were missing from `.env.example`.

## [2.9.1] - 2026-12-23

### Changed
- Tests grouped by package: `tests/agents`, `rag`, `core`, `api`, `interfaces`.
- Benchmark data moved to `evals/data/`.

## [2.9.0] - 2026-12-23

### Changed
- Default model is `gpt-6-luna`. OpenAI shuts down `gpt-4o-mini` on 2027-01-14; if your `.env` sets it, change it.
- Reasoning models (o-series, GPT-5, GPT-6) get `reasoning_effort` instead of `temperature`. New `REASONING_EFFORT` setting, default `none`.
- Prices for GPT-6 Luna/Terra/Sol/Astra and GPT-5 mini/nano.
- RAGAS 0.4 allowed.

## [2.8.3] - 2026-12-11

### Changed
- Dependency updates: LangChain 1.x, LangGraph 1.2, uvicorn, pypdf, Streamlit, ruff, GitHub Actions. Docker image on Python 3.13.
- PyO3 0.30 (`allow_threads` renamed to `detach`).
- Dependabot only raises minimum versions when needed.

### Added
- Contributing guide, security policy, code of conduct, issue and PR templates.

## [2.8.2] - 2026-12-11

### Changed
- Streamlit app restyled to match the web app.
- Dependabot for pip, cargo, GitHub Actions and Docker.

## [2.8.1] - 2026-12-04

### Changed
- Web app redesign: lighter palette, serif headings, plainer wording.
- README rewritten.
- MCP server moved to `halo/api/mcp.py`; tests split by topic.

## [2.8.0] - 2026-11-28

### Added
- Contextual chunk headers (`CONTEXTUAL_CHUNKS`, default `header`; `llm` adds a one-line summary).
- Small-to-big retrieval (`PARENT_CHUNK_SIZE`).
- Retrieval benchmark in CI (`evals/retrieval_eval.py`). Headers take hit@3 from 0.88 to 1.00, MRR from 0.78 to 0.93. Fails below 0.9.
- Unchanged files are skipped on re-upload (`SKIP_UNCHANGED`).
- `halo mcp`: MCP server with `ask`, `search`, `list_documents`.
- Answer feedback: web app buttons, `/api/v1/feedback`, `halo feedback --export`.
- Figure descriptions with a vision model (`VISION_MODEL`).

## [2.7.0] - 2026-11-28

### Added
- PDF tables extracted as Markdown chunks (`EXTRACT_TABLES`).
- OCR for scanned pages and image uploads via Tesseract (`OCR`, `OCR_LANG`). Included in the Docker image.
- Background uploads: `?background=true` returns a job; progress at `GET /api/v1/jobs/{id}`.
- Web app: upload progress, saved conversations, image uploads.
- Files that yield no text are reported instead of skipped silently.

## [2.6.0] - 2026-11-26

### Added
- Prompt-injection guard for retrieved and web text (`INJECTION_GUARD`); answers include `security_flags`.
- Per-question usage and cost (`usage`), with a spending limit (`MAX_COST_PER_QUERY_USD`).
- Prometheus metrics at `/metrics`.
- Cheaper model for small steps (`FAST_LLM_MODEL`) and a fallback model (`FALLBACK_LLM_MODEL`).
- Multi-hop search for questions that need follow-up lookups (`AGENTIC_SEARCH`, `MAX_HOPS`).

## [2.5.0] - 2026-11-26

### Added
- Web app served at `/`.
- Rust: sentence-evidence scoring and rank fusion in `halo-native` 0.2.0, same output as Python.
- `haloctl`, a Rust command-line client.

### Changed
- Rust moved to a `crates/` workspace; Docker files to `deploy/`.

## [2.4.0] - 2026-11-26

### Added
- Optional Rust BM25 index (`halo-native`), about 60x faster queries on 20k documents with identical scores. `HALO_NATIVE=0` disables it.

## [2.3.0] - 2026-11-26

### Added
- Sentence-level citations: each sentence carries its supporting passage, page and link. Unsupported sentences are flagged and lower confidence.

## [2.2.0] - 2026-11-26

### Added
- Follow-up questions (`history` in the API).
- Citation links to the original file and page.
- LangSmith tracing.
- Render blueprint.

## [2.1.0] - 2026-11-25

First packaged release: corrective RAG over PDFs, text and Markdown, with every answer checked against its sources.

### Added
- Hybrid search (Chroma + BM25), cross-encoder gate, batched grading.
- Citations with file, page and quote.
- Query rewrite and web search when local context is missing, with bounded retries.
- `halo` CLI, Streamlit app, FastAPI server with streaming.
- OpenAI or any OpenAI-compatible server (Ollama, vLLM).

### Fixed
- Web-search answers were always replaced by the fallback message.
- Relevance gate scores weren't monotonic.
- Path traversal in uploads.
- Re-uploads duplicated chunks; PDF pages were off by one.
- Cache served stale answers after uploads.

### Breaking
- Code moved to the `halo` package (`src/halo`). `run_cli.py` and `streamlit_app.py` replaced by `halo` and `halo ui`.
- `MAX_RETRIES` split into `MAX_REWRITES` and `MAX_REGENERATIONS`.

## [1.0.0]

Initial version.
