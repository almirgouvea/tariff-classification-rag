# CLAUDE.md

Context for AI coding assistants working in this repository.

## Project

Customs classification assistant: given a product description, it suggests the US tariff code (HTS) and cites the CBP customs rulings that support it. Built with RAG on Postgres + pgvector and LangChain, with evaluation and observability (Langfuse) as first-class parts of the system.

- **Purpose:** portfolio and learning project. The learning goals are RAG and how to choose a RAG configuration with measurements, LangChain, observability, and software engineering principles. Explain decisions and trade-offs: every choice states its alternatives and why it won, backed by a measurement where one exists.
- **README:** a short front page (live demo first, then numbered sections: business problem, results, assumptions, strategy, evaluation, rejected options, design decisions, engineering and security, usage, conclusion, next steps); detail goes to `docs/`, never back into the README.
- **Scope:** HTS chapter 85, New York rulings from 2025 on (368 kept, 256 in the index). Headline metric: accuracy at 6 digits (the Harmonized System level, shared internationally), also measured at 4 and 8 digits, plus citation accuracy, abstention rate, cost and latency per question.
- **Out of scope:** legal advice, replacing a customs broker, non-tariff restrictions, country-of-origin surcharges (Section 301), full schedule coverage.

## Inviolable rules

1. **No employer data.** Never add documents, numbers, examples or the name of any company the author works or worked for. Examples stay generic.
2. **No secrets in the repository.** No API keys, tokens or passwords in code, tests, fixtures, notebooks or docs. Configuration comes from environment variables (`.env`, which is gitignored). `.env.example` holds variable names and local-only placeholder values.
3. **No personal data** in code, docs, commits or test data.
4. **English** for README, code, identifiers, comments and commit messages. The repository is public.
5. **No evaluation leakage.** Rulings in the dev or test set never enter the search index, and neither do their near-duplicates (`evals/index_exclusions.csv`) or rulings that revoke or modify them. Cited precedents stay in the index.
6. **Every LLM provider call is mocked in `tests/`.** Real-model runs belong in `evals/`.
7. **Secrets never reach logs or errors.** Keys are `SecretStr`; the database URL is `repr=False`; connection errors never include libpq's message, because it can echo part of the URL. Every new error path that touches configuration gets a test asserting that no secret appears in the full traceback.
8. **Polite, authorized data collection.** Never bypass reCAPTCHA, call CROSS search/export/bulk endpoints, or enumerate ruling numbers. The only CROSS call is `GET /api/ruling/{number}`, at most 1 request per second (retries included), with the generic User-Agent in `sources/http.py`. Raw ruling text stays in `data/raw/` (gitignored) because rulings name requesters; committed manifests hold numbers, dates, codes and links only. Fetching the numbers already listed in the committed manifest (`ingestion fetch-rulings`) is not enumeration.
9. **The test set never chooses a configuration.** Compare and tune on `evals/dev.jsonl`; run `evals/test.jsonl` only to report a configuration already chosen. `evaluation run --set test` refuses to run when `GITHUB_ACTIONS=true`.

## Security rules for upcoming stages

Write each rule's test in the stage that introduces the risk.

| Stage | Risk | Rule |
| :---- | :---- | :---- |
| 6–9 (RAG, agent) | **Indirect prompt injection:** retrieved ruling text enters the prompt, and a document saying "ignore your instructions" is the classic RAG attack | Put retrieved content in a clearly delimited data section of the prompt, never in the instructions. Validate the LLM output with Pydantic and accept a code only if it exists in the HTS. Citations must point to chunks that were actually retrieved |
| 6–9 | Direct prompt injection by the user ("change the rules", "show other data") | The LLM sees only public data (rulings, HTS) and has no write tools, so it can't leak or change anything. Keep it that way; agent tools are read-only |
| 7 (hybrid search) | SQL injection through the question text | Always pass user text as a query parameter (`%s` / `plainto_tsquery(%s)`), never by string formatting |
| 8 (API) | Cost abuse (oversized or repeated questions) | Max length on the product description (Pydantic), a cap on retrieved chunks and LLM output tokens, and a per-client rate limit |
| 8 (API) | Database privileges | The application connects with a read-only role, never the `postgres` superuser; ingestion uses a separate writer role |
| 8 (API) | Error details | Clients get generic error messages; details go to server logs only, without secrets |
| 12 (demo) | XSS from ruling text or LLM output | Escape all text rendered in HTML; never render LLM output as raw HTML/Markdown with HTML enabled |

## Commands

```bash
uv sync                          # install (Python 3.13, locked deps)
cp .env.example .env             # once per clone; Compose and Settings read it
uv run ruff check .              # lint
uv run ruff format .             # format
uv run mypy                      # strict type check (src and tests)
uv run pytest                    # unit tests only (integration deselected by default)
uv run pytest tests/unit/rag/test_llm_only.py::test_valid_code_is_returned_with_its_cost  # one test (or -k PATTERN)
docker compose up -d --wait      # Postgres 17 + pgvector
uv run pytest -m integration     # integration tests on TEST_DATABASE_URL (never DATABASE_URL); skip locally without it, fail in CI
uv run python -m tariff_classifier.sources fetch-hts        # HTS ch. 85 + basic editions (network)
uv run python -m tariff_classifier.sources collect-rulings  # seeds in data/raw/cross_search + citations (network)
uv run python -m tariff_classifier.sources coverage         # rebuild data/manifest from disk only
uv run python -m tariff_classifier.evalset build            # select, draft and publish the dev/test sets (reads data/raw)
uv run python -m tariff_classifier.evaluation run --classifier NAME [--set test]  # score a classifier; writes evals/runs/<id>/
uv run python -m tariff_classifier.evaluation run --classifier llm-only   # paid: Claude Haiku 5.5, needs ANTHROPIC_API_KEY; Langfuse optional
uv run python -m tariff_classifier.evaluation run --classifier rag-vector --collection sections__voyage-4-large [--sources all|rulings]  # paid; needs DATABASE_URL + the collection's embedding key
uv run python -m tariff_classifier.evaluation run --classifier rag-vector --collection sections__voyage-4-large --model qwen/qwen4-35b-a3b  # stage 10: another catalog model (rag/models.py); NVIDIA models need NVIDIA_API_KEY (free trial, records inputs)
uv run python -m tariff_classifier.evaluation retrieval --collection NAME [--sources all|rulings]  # search alone on dev (hit@k, MRR); writes evals/retrieval/
uv run python -m tariff_classifier.evaluation retrieval-rank     # rank the measured searches and name at most 2 finalists
uv run python -m tariff_classifier.evaluation retrieval --collection NAME --search vector|fts|hybrid --rerank none|nvidia|voyage  # a stage-7 variant; writes evals/retrieval/variants/
uv run python -m tariff_classifier.evaluation retrieval-rank --variants --collection NAME   # single finalist strictly above vector, or "vector stays"
uv run python -m tariff_classifier.evaluation retrieval-compare --collection NAME VARIANT_A VARIANT_B  # case-by-case rank moves (sign test), hit@8/hit@1 McNemar
uv run python -m tariff_classifier.evaluation report RUN_ID      # recompute a run's metrics from its files
uv run python -m tariff_classifier.evaluation compare RUN_A RUN_B  # paired comparison (McNemar) on the same set
uv run python -m tariff_classifier.ingestion build --dry-run   # counts + review report in data/raw/ingestion; no DB, no key
uv run python -m tariff_classifier.ingestion build             # embed (NVIDIA_API_KEY) and rebuild the collection in DATABASE_URL (Supabase)
uv run python -m tariff_classifier.ingestion build --chunking windows --embedding voyage-4-large --yes  # other collection (VOYAGE_API_KEY, via MongoDB Atlas)
uv run python -m tariff_classifier.ingestion apply-schema      # apply schema.sql alone (e.g. the stage-7 full-text column); writes to DATABASE_URL
uv run python -m tariff_classifier.ingestion create-reader     # create/update the read-only role classifier_reader (READER_DB_PASSWORD); writes to DATABASE_URL
uv run python -m tariff_classifier.ingestion fetch-rulings [--into DIR]  # fetch the indexed rulings listed in data/manifest/rulings.csv (network, 1 req/s)
uv run python -m tariff_classifier.evaluation retrieval-gate --collection NAME [--tolerance 1]  # CI gate: hit@8 on dev vs the published baseline
uv run python -m tariff_classifier.evaluation run --classifier rag-api --collection sections__voyage-4-large  # paid; the chosen config through the HTTP layer (READER_DATABASE_URL)
uv run python -m tariff_classifier.evaluation run --classifier rag-agent --collection sections__voyage-4-large  # paid; the stage-9 agent (DATABASE_URL, ANTHROPIC_API_KEY, VOYAGE_API_KEY)
uv run uvicorn tariff_classifier.api.app:app                 # local API (READER_DATABASE_URL, ANTHROPIC_API_KEY, VOYAGE_API_KEY)
uv run python -m tariff_classifier.mcp_server               # MCP server over stdio (same variables as the API); clients run it with uv --directory
uv run python -m tariff_classifier.demo record [--yes]      # paid, ~$0.01: answer demo/examples.json through the API's service; writes demo/answers.json
uv run python -m tariff_classifier.demo build               # offline: render site/index.html from demo/answers.json and the test run's metrics
```

## Architecture

Package `src/tariff_classifier/`:

| Module | Responsibility | Must not |
| :---- | :---- | :---- |
| `domain/` | Domain types (`HTSCode`, rulings, results) and own `Protocol` interfaces | Import database, HTTP, LangChain or LLM code |
| `ingestion/` | Select kept rulings from the manifest, split them by section or into 400-token windows, redact requesters (reuses `evalset.redact`) and refuse leftover personal data, add HTS ch. 85 lines, embed (NVIDIA Nemotron or Voyage), rebuild one collection (`rag` schema) in one transaction that checks the exclusions; writes `data/manifest/index_<collection>.json` | Answer questions |
| `retrieval/` | Search as LangChain `BaseRetriever`s on a read-only connection: `PgVectorRetriever` (exact cosine, embedding model read from `rag.collections`, stage 6); `PgFullTextRetriever` (generated `tsvector`, OR query, `ts_rank_cd`), `HybridRetriever` (RRF, k = 60) and `RerankRetriever` (NVIDIA or Voyage `BaseDocumentCompressor`, 30 candidates) in stage 7. `search.py` holds `SearchSpec` and `compose_retriever`, shared by the evaluation and `rag-vector` (`--search`, `--rerank`); `vector.py` also holds `ruling_reader` (every chunk of one ruling, for the agent's `get_ruling`) | Generate answers |
| `rag/` | `classify_product` use case: retrieve, prompt, validate (Pydantic), cite. Holds the LLM-only classifier (stage 4), the vector RAG classifier and its prompt (stage 6: citations kept only if retrieved), the answer schemas and HTS check, prices and cost, and optional Langfuse tracing (one `classify_product` run per answer, so one trace per question; only Langfuse's own spans are exported). `models.py` (stage 10) is the model catalog (`ModelSpec`, `MODELS`) and the NVIDIA adapter (`build_nvidia_model`); `answer.stop_reason` reads Anthropic and OpenAI-style stop reasons | Depend on a concrete database; import `evaluation/` or `sources/` |
| `agent/` | Stage 9: `AgentClassifier` on LangChain's `create_agent` (`ProviderStrategy(RagAnswer)`, `ModelCallLimitMiddleware` at 8 calls, `step_limit` when hit); read-only tools `search`, `hts_lookup`, `get_ruling` bound to a per-question `QuestionState` (lock, budget of 10 tool calls, `get_ruling` only for rulings a search returned in an earlier turn); `CallLedger` callback records usage and stop reasons and calls `QuestionState.model_turn`, which reserves each tool's step in the order the model asked; each step goes to `Classification.steps` for the process metrics | Write anything; import `evaluation/` |
| `api/` | FastAPI service (stage 8): `create_app(load)` with a lifespan that opens a `ConnectionPool` (1–4) on `READER_DATABASE_URL` and refuses a role that can write; `POST /classify`, `GET /health`; in-memory `RateLimiter`; `is_unavailable` maps provider/database errors to 503; generic bodies, logs without the description | Hold business rules; import `evaluation/` |
| `mcp_server/` | Stage 11: `create_server(service)` exposes `classify`, `search`, `hts_lookup` and `get_ruling` (read-only annotations) over the API's `Service` (`load_service`, read-only role); the three research tools reuse the agent's stateless functions (`parse_query`, `format_search`, `parse_hts_prefix`, `format_hts_lines`, `format_ruling`) and `classify` reuses `api/response.build_response`; every tool catches its own errors (generic message, exception class in the log); `cli.main` maps startup errors to one stderr line | Write anything; print to stdout (the protocol channel); import `evaluation/`
| `demo/` | Stage 12: `record.py` answers the fixed test cases in `demo/examples.json` once through the read-only `Service` and writes `demo/answers.json` (recorded time, commit, config, and `matches`: CBP's 10-digit code, or an `out_of_scope` abstention; re-checked whenever the file is loaded); `site.py` renders the static page (no JavaScript, CSP, every value through `html.escape`, CBP links rebuilt from a valid ruling number, only matching examples shown); `.github/workflows/pages.yml` builds and deploys it | Call a provider in `build`; render recorded text unescaped; link to a URL taken from recorded data |
| `assembly.py` | Composition root: `build_rag_classifier` (retriever, model, prompt, HTS table, run config) shared by `evaluation/registry.py` and the API; `make_agent_classifier` and `agent_config` (the chosen search, agent prompt and tools hashes, limits) for `rag-agent` | — |
| `errors.py`, `hashing.py`, `embeddings.py`, `hts_table.py` | Neutral helpers the service needs without importing `ingestion/`, `sources/` or `evaluation/`: `ConfigurationError`, `file_sha256`, embedding specs and builder, HTS codes/lines/duty rates | Import adapters |
| `sources/` | Network adapters for CBP CROSS and USITC HTS, the citation-following collector, the manifest and coverage report. Tests use `httpx.MockTransport`, never the network | Be imported by `rag/` or `retrieval/` at query time |
| `evalset/` | Offline: select, draft, redact and publish the dev and test sets and `evals/index_exclusions.csv` from the manifest and raw rulings; `evals/review.csv` holds the author's review | Be imported by `rag/` or `retrieval/` |
| `evaluation/` | Run a classifier (a function: description -> `Classification`) over `evals/dev.jsonl` or `test.jsonl`, score it (abstention counts as wrong; Wilson intervals), score citations from the manifest's codes, compare runs (McNemar), keep runs in `evals/runs/`; measure the search alone (`evaluation/retrieval.py`, results in `evals/retrieval/`). Classifiers are registered by name in `evaluation/registry.py` | Be imported by `rag/`, `retrieval/` or `api/` |
| `config.py` | `ProviderSettings` (keys as `SecretStr`), `Settings` (+ `DATABASE_URL`, the writer) and `ServiceSettings` (+ `READER_DATABASE_URL` and the API limits), from the environment | — |
| `db.py` | Connection and `check_health` | — |

Model and retrieval use LangChain's interfaces (`BaseChatModel`, `BaseRetriever`) directly; own `Protocol`s exist only where LangChain has none (tariff lookup, ruling repository).

### How a classifier plugs into the evaluation harness

- **Contract:** a classifier is `description -> Classification`. `code=None` means it abstained, and `abstain_reason` says why (`out_of_scope`, `invalid_code`, `refused`, `unparsable`). An abstention counts as wrong on in-scope cases; an out-of-scope case is right whenever no code comes out.
- **Registration:** `evaluation/registry.py` maps a name to a `Factory(FactoryContext) -> Classifier(classify, config, close)`. The context holds the data dir, the index exclusions, the run id, the set name and, for `rag-vector`, the collection and sources, but never `evals/`, so no classifier can read the labels. `close` runs after the run, even on Ctrl+C (it flushes Langfuse traces).
- **`config` is public and identifies the run.** It goes into the committed `evals/runs/<id>/run.json`, and its hash is checked on `--resume`, together with the commit and the set's hash. Put everything that changes answers in it (model, effort, prompt hash, HTS files hash, prices), never a key. A dirty tree blocks test-set runs and every resume.
- **Billed calls never raise.** Once the provider has answered, a refusal, an unreadable reply (including one cut at `max_tokens`, which LangChain would otherwise repair) or an invented code becomes an abstention that still carries `cost_usd`. Errors before an answer raise; the runner records only the exception class (rule 7), and `--resume` retries them.
- **Faking the LLM in tests:** pass `LlmOnlyClassifier` a `RunnableLambda` that returns the `include_raw` dict `{"raw": AIMessage(usage_metadata=..., response_metadata={"stop_reason": ...}), "parsed": LlmAnswer | None, "parsing_error": ...}`. For Langfuse, monkeypatch `rag.tracing.Langfuse` and `rag.tracing.RedactingCallbackHandler` (Langfuse's handler whose four error hooks pass on a `RedactedError` holding only the class name). Rerankers are faked with a small `BaseDocumentCompressor` that sets `relevance_score` (`tests/unit/retrieval/test_rerank.py`); real reranker classes are only constructed, never called. NVIDIA's trial retires models without notice (HTTP 410): check a model with one live call before planning on it. Evaluation-case helpers are `case()` and `pred()` in `tests/unit/evaluation/cases.py`.
- **Faking other models in tests:** `rag.models.nvidia_structured` wraps any Runnable that returns an `AIMessage` (OpenAI-style `response_metadata={"finish_reason": ...}`), so tests pass a `RunnableLambda`; `ChatNVIDIA` is only constructed (monkeypatched as `models.ChatNVIDIA`), never called. `make_classifier` and `make_rag_vector` take `build_other(spec, settings, schema)` for non-Anthropic models.
- **Faking the agent in tests:** `ScriptedChat` in `tests/unit/agent/fakes.py` replays `AIMessage`s in order (`call(name, id, **args)` for a tool turn, `final(json_text, stop_reason)` for the answer); every reply needs `usage_metadata`, or the ledger has no cost. `create_agent` raises `StructuredOutputError` on an answer that does not parse and drops the messages; the classifier turns it into `unparsable` and the ledger keeps the cost. Retrievers and ruling readers are plain fakes; `make_rag_agent` takes `build_chat`, `open_retriever` and `open_ruling_reader`.
- **Faking the API in tests:** pass `create_app` a `load` that returns `fake_service(...)` from `tests/unit/api/fakes.py` (with `rag_result`, `chunk`, `table` and `healthy`); errors that the API maps to 503 come from `api/errors.is_unavailable` (Anthropic errors take `httpx2` requests). `tests/integration/test_api.py` builds the real service with `partial(build_rag_classifier, ...)`, fake embeddings and a fake model.
- **Faking the MCP server in tests:** `create_server(fake_service(...))` with `fake_service` from `tests/unit/api/fakes.py` (it takes `search` and `read_ruling`), called through `mcp.client.Client(server)` inside `anyio.run`; `tests/unit/mcp_server/stdio_fake.py` serves the fake over real stdio for `StdioServerParameters`.

## Conventions

- Test first: write the failing test, watch it fail, then implement.
- Small commits, work on a branch, merge by pull request with CI green.
- No improvement without a number: every RAG change is measured against the baseline on the same dev set (the test set only reports, rule 9) and recorded in `docs/results.md` (the README's short tables carry only the headline numbers).
- Every new design choice gets a row in `docs/design-decisions.md`, under its theme (decision, alternatives, why); the README lists only the key ones.
- Add a dependency only in the change that uses it.
- Design docs and plans live in `docs/superpowers/` (written in Portuguese for the author). This folder is gitignored and never published.

## Current stage

Stages 0 (foundation), 1 (data collection), 2 (evaluation sets) and 3 (evaluation harness) are done. The corpus has 368 kept NY chapter 85 rulings from 2025 on; `evals/dev.jsonl` and `evals/test.jsonl` hold 55 cases each (50 chapter 85, 5 out of scope from chapters 84/90), and `evals/index_exclusions.csv` lists the 118 rulings the index must never contain. Stage 3 added `tariff_classifier.evaluation` and two trivial floors (always abstain; most common code, 2% at 4 digits on test). Stage 4 is done: the `llm-only` classifier (Claude Haiku 5.5 through LangChain, no retrieval, optional Langfuse tracing) scores 42% at 6 digits on test (48% on dev), with 42% in-scope abstention, mostly codes the HTS does not have. Stage 5 is done: `tariff_classifier.ingestion build` rebuilt the collection `sections__nemotron-3.5-embed-1b` in Supabase (schema `rag`): 256 rulings split into description/analysis/holding chunks plus 982 HTS lines, 1,633 chunks of 2048 dimensions; its manifest is `data/manifest/index_sections__nemotron-3.5-embed-1b.json`. Stage 6 is done: four collections in Supabase (`sections`/`windows` × `nemotron-3.5-embed-1b`/`voyage-4-large`, manifests in `data/manifest/`); the search alone on dev chose `sections__voyage-4-large` over all sources (hit@8 92%); the `rag-vector` classifier (8 chunks, Claude Haiku 5.5) scores 78% at 6 digits on test (82% on dev), McNemar p < 0.0001 against the LLM-only baseline, with 6% in-scope abstention and 95% citation precision. Stage 7 is done: `rag.chunks` has a generated `tsvector` column; seven search variants (vector, full-text, hybrid, each with NVIDIA `nemotron-3.5-rerank-1b` or Voyage `rerank-3`) were measured on dev (`evals/retrieval/variants/`); the single finalist `hybrid+voyage` tied `rag-vector` on dev (82% at 6 digits, 2 gained / 2 lost, p = 1.0) at 2.7× the cost, so vector RAG stays and the test set was not run. Stage 8 is done: a local FastAPI service (`api/`, built by `assembly.py`) on the read-only role `classifier_reader` (created in Supabase with `ingestion create-reader`; the API reads `READER_DATABASE_URL`), rate limits, generic errors, and the duty rate from the local HTS. The `rag-api` run through the HTTP layer scored 80% at 6 digits on dev (`evals/runs/20261216-025029-rag-api-dev`; 1 gained / 2 lost against the stage-6 dev run, p = 1.0), $0.0007 and 4.0 s median per question. `.github/workflows/evals.yml` holds the retrieval gate and a weekly dev run; by choice no GitHub secrets are configured, so both skip with a warning, the schedule is commented out, and the retrieval gate runs locally before any pull request that changes the search. Stage 9 is done: the `rag-agent` classifier (`agent/`, LangChain `create_agent` on Haiku 5.5 with read-only tools `search`, `hts_lookup`, `get_ruling`; runs record `steps`, and the report shows process adherence) scored 82% at 6 digits on dev in run 1 and 86% in run 2 after a prompt change (`evals/runs/20261216-142750-rag-agent-dev`; 4 gained / 2 lost against the stage-6 dev run, p = 0.69) at $0.0032 and 8.9 s median per question, so the chain stays and the test set was not run. Stage 10 is done: `rag-vector --model` runs the chosen pipeline on a catalog model (`rag/models.py`); on dev, Qwen4 35B-A3B tied Haiku (82%, 3 gained / 3 lost, p = 1.0) and Nemotron 3.5 Lightning trailed (78%, 2 / 4, p = 0.69), both free on the NVIDIA trial but 15–43 s median per question, so Haiku stays and the test set was not run; runs record input and output tokens per question. Stage 11 is done: `python -m tariff_classifier.mcp_server` serves `classify`, `search`, `hts_lookup` and `get_ruling` over stdio (official SDK `mcp` 2.x, `MCPServer`) on the API's read-only service; keys stay in `.env` (the client runs the server with `uv --directory`, never `-e KEY=...`), and `.mcp.json` is gitignored. Stage 12 is done: a static demo page (`demo/`) shows 9 test cases the published `rag-vector` run answered correctly (8 in chapter 85 plus 1 out-of-scope abstention), recorded once through the real service (all 9 matched CBP again), next to CBP's code; GitHub Pages builds it in CI from `demo/answers.json`, and `docs/demo.gif` is made from page screenshots. The README rework is done too (PR #19): a short front page for hiring readers (demo first, numbered sections like the author's earlier projects), with the detail in `docs/` (`results.md`, `design-decisions.md`, `data.md`, `architecture.md`, `usage.md`). Outside `docs/results.md`, docs describe the current system without stage labels. The project is complete; any new work starts from the README's Next Steps.
