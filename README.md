# Customs Classification Assistant

[![CI](https://github.com/almirgouvea/tariff-classification-rag/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/almirgouvea/tariff-classification-rag/actions/workflows/ci.yml)

A RAG assistant that suggests the tariff classification of an imported product and **cites the customs rulings that support it**, so an analyst can check the answer before the goods ship.

> **Status:** all 12 stages are done. Vector RAG over 256 chapter 85 rulings and the HTS scores 78% at 6 digits on the test set (42% for the LLM alone), and it runs as a local FastAPI service on a read-only database role. A tool-using agent scored 86% on dev against the chain's 82%, a gain within noise at 4.6 times the cost, so the chain stays. Two free open-weight models in the same pipeline tie or trail Claude Haiku on dev (82% and 78% against 82%) at 4 to 10 times the latency, so Haiku stays. The service also runs as a local MCP server, so MCP clients such as Claude Code can use it. See the [results](#results) and the [roadmap](#roadmap).

**Demo:** [live page](https://almirgouvea.github.io/tariff-classification-rag/), with answers recorded from the real system. It shows selected test cases the system got right, each next to CBP's own ruling; every answer, right or wrong, is in the [published predictions](evals/runs/20261215-195519-rag-vector-test/predictions.jsonl).

![The demo page: a gallery of products with their suggested codes, then one answer with the rulings it cited](docs/demo.gif)

## The problem

When an imported product is declared under the wrong tariff code, customs can hold the shipment until it is reclassified. The cargo sits for days, the importer pays storage (and container demurrage), and may also owe fines and the duty difference. Much of the cost comes from the delay, not the tariff itself.

Finding the right code means reading the tariff schedule and searching past customs rulings for similar products. This is slow, and getting it wrong is expensive.

## Who it is for

A trade compliance analyst who needs a **first classification and the sources to verify it**, before the shipment leaves or the import declaration is filed.

## What it does, and what it does not

**Input:** a product description. **Output:**

- the most likely tariff code;
- the customs rulings on similar products that support it, quoted with the relevant passage;
- a confidence signal; when the evidence is weak, it says it found nothing instead of guessing;
- the duty rate for that code, from the tariff schedule.

**Out of scope:** replacing a licensed customs broker, legal advice, non-tariff restrictions (licenses, hazardous-goods shipping rules), country-of-origin surcharges (e.g. Section 301) in v1, and full schedule coverage (v1 covers one chapter, likely chapter 85).

> **Disclaimer:** this project is a portfolio and learning project. Its output is not legal or customs advice.

### Data

| Source | What it is | Use |
| :---- | :---- | :---- |
| [CBP CROSS](https://rulings.cbp.gov/) | US Customs classification rulings: each describes a product and states its correct code | Search corpus **and** ground truth for evaluation |
| [USITC HTS](https://hts.usitc.gov/) | US Harmonized Tariff Schedule, in structured form | Duty-rate lookup; checking that ground-truth codes exist |

**Why US data, and why 6 digits matter:** the first 6 digits of a tariff code are the **Harmonized System**, shared by 200+ countries (including Brazil's NCM). Digits 7–10 are national. The headline metric is therefore 6-digit accuracy, which transfers beyond the US.

## Data collection

Stage 1 collects US Customs rulings for chapter 85 (electrical machinery and electronics) and the tariff schedule, reproducibly and politely.

```bash
# 1. Save CROSS search results from the browser (CSV export or page) into data/raw/cross_search/
uv run python -m tariff_classifier.sources fetch-hts        # HTS chapter 85 + yearly basic editions
uv run python -m tariff_classifier.sources collect-rulings  # seeds, then the rulings they cite
uv run python -m tariff_classifier.sources coverage         # rebuild the manifest from disk only
```

- **Discovery without scraping.** CROSS search is protected by reCAPTCHA, so the collector never calls it and never enumerates ruling numbers. It starts from ruling numbers saved in the browser, fetches each one from the public `GET /api/ruling/{number}` endpoint, and follows the links that kept rulings make to other rulings (citations, revocations, modifications). One request per second, retries included.
- **Resumable.** Every response is cached on disk (404s too), so a rerun continues where the last one stopped and spends no requests on what it already has.
- **What is committed, and what is not.** Ruling texts name the people and companies who asked for them, so raw files stay in `data/raw/` (gitignored). The repository holds [`data/manifest/`](data/manifest/): one row per ruling with numbers, dates, codes, links and the SHA-256 of the raw file, plus the HTS provenance and a [coverage report](data/manifest/coverage.md).
- **Tariff schedule versions.** The HTS API always serves the current revision and cannot return an older one, so the raw file, its release name and its hash are the provenance. Because the schedule changes even within a year (between the 2026 basic edition and Revision 23, chapter 85 lost 8 statistical codes and gained 17), each ruling's codes are also checked against an approximation of the codes valid during its year: that year's basic edition plus the next one (or the current revision, for the latest year). This separates nomenclature changes from extraction errors, but it is a signal, not proof: a code introduced early in the following year also passes. In the collected data, 17 kept rulings use codes missing from today's schedule, but only 1 fails the check for its own year; the other 16 are codes the schedule removed after the ruling.

**Collection** (HTS 2026 Revision 23; NY rulings dated 2025 or later; seeds from two CROSS exports: the latest rulings across all chapters, and a chapter 85 search):

| Step | Rulings |
| :---- | ----: |
| Checked | 768 |
| Not found | 3 |
| Excluded: headquarters (HQ) collection | 32 |
| Excluded: dated before 2025 | 11 |
| Excluded: no tariff code (mostly country-of-origin rulings) | 73 |
| Excluded: no chapter 85 code | 281 |
| **Kept** | **368** |

Kept rulings concentrate where imports of electronics do: 8543 (other electrical apparatus, 71), 8544 (cables, 49), 8518 (audio, 46), 8507 (batteries, 24), 8537 (control panels, 22), 8517 (communication devices, 21) and 8536 (connectors and switches, 20). Headings with fewer than 5 kept rulings are flagged in the [coverage report](data/manifest/coverage.md); questions about them test abstention. Recent rulings rarely cite others within the date range, so almost every kept ruling came from the seeds. The corpus is larger than the 50–100 rulings first planned; which rulings go into the test set and the index is decided, with numbers, in stages 2 and 5.

## Evaluation sets

Stage 2 holds out the questions the assistant is scored on, and the list of rulings the search index must never contain.

```bash
uv run python -m tariff_classifier.evalset build   # select, draft, and publish once every case is reviewed
```

- **What a case is.** The question is the paragraph in which CBP describes the product, cut before the first sign of its reasoning (a tariff code, a heading, a legal note, a reference to another ruling). Requester names are replaced with `[requester]` (13 of 110 cases); brand names stay, because a real user would include them. The expected answer is the ruling's tariff code.
- **Two sets.** [`evals/dev.jsonl`](evals/dev.jsonl) (55 cases) is used to compare and tune configurations. [`evals/test.jsonl`](evals/test.jsonl) (55 cases) is run only to report the configuration already chosen, so the reported number was not used to pick it.
- **Out-of-scope cases.** Each set has 5 rulings classified in chapter 84 (machinery) or 90 (instruments), the chapters whose products are most easily mistaken for chapter 85 ones. Their expected answer is `null`: the assistant should abstain.
- **Selection.** Seeded (reproducible) and stratified by heading in proportion to the candidates, one case per group of near-duplicates. All cases from one requester go to the same set. The script writes [`evals/review.csv`](evals/review.csv); every case was then read before publishing. One was dropped because redaction removed a product word, and its replacement was edited to remove a tariff term that gave away the heading. `review.csv` records each decision.
- **`index_support`.** Each in-scope case records how many kept rulings of its heading stay in the index (median 15). 30 cases have fewer than 5 and 5 have none: these measure what the assistant does with little evidence.

| Step | In scope (ch. 85) | Out of scope (ch. 84, 90) |
| :---- | ----: | ----: |
| Candidates: one product code, valid in today's schedule and in its year's, in force | 304 | 68 |
| Description extracted cleanly (30–400 words, no reasoning) | 247 | 40 |
| After the cap of 3 per requester | 176 | 39 |
| **Selected** (dev + test) | **50 + 50** | **5 + 5** |

The 100 in-scope cases cover 33 headings, led by 8543 (23), 8544 (9), 8517 (7) and 8537 (7). One requester filed 57 of the 247 usable rulings, which is why the cap exists.

**Index exclusions:** the 110 cases plus 8 near-duplicates of them, 118 rulings in all. Near-duplicates are rulings whose sets of 8-word sequences have a Jaccard similarity of at least 0.7 (shared sequences divided by all distinct sequences of the two texts); CBP often issues nearly identical rulings for variants of one product. No collected ruling revokes or modifies a case.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline (stages 1, 2 and 5)"]
        RAW["data/raw<br/>CROSS rulings + HTS"] --> ING["ingestion<br/>parse → chunk → embed"]
        TEST["evals/index_exclusions.csv"] -. "excluded IDs" .-> ING
    end

    ING --> DB[("Postgres + pgvector<br/>chunks, embeddings,<br/>full-text index")]

    subgraph Online["Online (stages 4, 6 to 8)"]
        API["api<br/>FastAPI"] --> UC["rag<br/>classify_product use case"]
        MCP["mcp_server<br/>stdio (stage 11)"] --> UC
        MCP --> RET
        UC --> RET["retrieval<br/>hybrid search + rerank<br/>(BaseRetriever)"]
        UC --> LLM["LLM<br/>(BaseChatModel: Claude, or open-weight via NVIDIA)"]
        UC --> TAR["TariffLookup<br/>(own Protocol)"]
        RET --> DB
        TAR --> DB
    end

    UC --> OUT["ClassificationResult<br/>code + citations + confidence<br/>+ disclaimer"]

    OBS["Langfuse<br/>traces, cost, latency"] -.-> UC
    EV["evals<br/>real model, scored"] --> UC
```

| Component | Does | Does not |
| :---- | :---- | :---- |
| `domain` | Problem types (`HTSCode`, rulings, results) and own interfaces (`TariffLookup`, `RulingRepository`) | Import database, HTTP or LLM code |
| `ingestion` | Select the kept rulings from the manifest, split each one into description, analysis and holding (or into fixed-size windows), redact the requester and refuse any ruling where personal data is left; add one document per current HTS chapter 85 line; embed every chunk and rebuild one collection in Postgres in a single transaction. **Refuses any ruling in `evals/index_exclusions.csv`** | Answer questions |
| `retrieval` | Search as a LangChain `BaseRetriever`, on a read-only connection. Since stage 6: exact cosine search over one collection in pgvector. Since stage 7: Postgres full-text search, hybrid search (reciprocal rank fusion) and reranking (NVIDIA or Voyage), composed from one search spec shared by the evaluation and the classifier | Generate answers |
| `rag` | The use case: retrieve → prompt → LLM → validate output → attach citations and disclaimer. Since stage 4: the LLM-only classifier, its prompt, the answer schema and the check that a code exists in the HTS, cost from token counts, optional Langfuse tracing. Since stage 6: the vector RAG classifier, its separate prompt and the citation check. Since stage 10: a catalog of models (Claude Haiku 5.5 and two open-weight models through NVIDIA) and one reader of stop reasons for both API formats | Know which database is behind retrieval |
| `agent` (stage 9) | A tool-using agent (`create_agent`) with three read-only tools: `search`, `hts_lookup` and `get_ruling`. Per-question state, a hard limit on model calls and a soft budget on tool calls; records each step for the process metrics | Write anything; serve rulings it has not found |
| `mcp_server` (stage 11) | The four read-only tools (`classify`, `search`, `hts_lookup`, `get_ruling`) over stdio for MCP clients, on the API's service and read-only role | Write anything; print to stdout, which carries the protocol |
| `api` (stage 8) | HTTP: input validation, rate limits, generic error responses, the duty rate looked up in the local HTS, citations with the retrieved passages. Refuses to start on a database role that can write | Hold business rules |
| `assembly` (stage 8) | The composition root: builds the search, model, prompt and HTS table once, for both the evaluation and the API, so they serve the same system | Answer questions itself |
| `evalset` | Build the dev and test sets from the collected rulings | Score anything |
| `evaluation` | Run a classifier over the dev or test set, score it (accuracy and citations) and compare runs; measure the search alone and pick the configurations worth an LLM run | Be imported by `rag`, `retrieval` or `api` |
| `evals/` | Run the real model against ground truth and compute metrics | Run on every pull request |

**Chain first, agent later:** classification always follows the same steps (search, decide, cite), so it is a fixed chain. An agent is added in stage 9 and kept only if it measurably beats the chain.

**Leakage guard:** rulings in the dev or test set never enter the search index, and neither do their near-duplicates or rulings that revoke or modify them, since those repeat the correct answer. Cited precedents stay: a ruling on a similar product is the evidence the assistant should find. The list is [`evals/index_exclusions.csv`](evals/index_exclusions.csv).

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/). Docker runs the Postgres used by the integration tests; the real search index lives in Supabase (below).

```bash
uv sync                          # installs Python 3.13 and locked dependencies
cp .env.example .env             # local settings; never commit .env
docker compose up -d --wait      # Postgres 17 + pgvector
uv run pytest                    # unit tests (no database, no LLM)
uv run pytest -m integration     # integration tests against the database
```

Code quality: `uv run ruff check .`, `uv run ruff format .`, `uv run mypy`. CI runs all of them on every pull request.

To run the LLM classifiers (paid calls), put an Anthropic API key in `.env` as `ANTHROPIC_API_KEY`. Tracing is optional: with `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` from a free [Langfuse Cloud](https://cloud.langfuse.com) project, each run appears as one Langfuse session with a trace per case. Without them, the run works the same, without traces.

```bash
uv run python -m tariff_classifier.evaluation run --classifier llm-only   # dev set, a few cents
uv run python -m tariff_classifier.evaluation run --classifier rag-vector --collection sections__voyage-4-large  # needs the index below
uv run python -m tariff_classifier.evaluation run --classifier rag-vector --collection sections__voyage-4-large --search hybrid --rerank voyage  # a stage 7 variant
```

### Building the search index

The index lives in a free [Supabase](https://supabase.com) project; embeddings come from NVIDIA's free trial endpoint.

1. Create a Supabase project in the region nearest you (this project uses São Paulo).
2. Copy the **session pooler** connection string (Connect → Session pooler; IPv4, port 5432) into `.env` as `DATABASE_URL`. The free direct connection is IPv6 only.
3. Enable the `vector` extension (Database → Extensions → vector).
4. Turn off the Data API (Project Settings → Data API): nothing uses it, and the index tables are hidden from it anyway.
5. Create a key at [build.nvidia.com](https://build.nvidia.com) and put it in `.env` as `NVIDIA_API_KEY`.
6. For the second embedding model (Voyage AI, the provider Anthropic recommends), create a model API key in [MongoDB Atlas](https://cloud.mongodb.com) (AI Model APIs → Create model API key; no cluster needed) and put it in `.env` as `VOYAGE_API_KEY`. The first 200M tokens per model are free.

```bash
uv run python -m tariff_classifier.ingestion build --dry-run   # local files only: counts and a review report
uv run python -m tariff_classifier.ingestion build             # embed and rebuild the collection
uv run python -m tariff_classifier.ingestion build --chunking windows --embedding voyage-4-large  # another collection
```

The dry run needs neither the database nor the key. It writes the refused rulings and a sample of 20 chunks to `data/raw/ingestion/` (gitignored, since it holds ruling text) for review. A build writes `data/manifest/index_<collection>.json` with the input hashes, counts and cost, and never any text. Integration tests read `TEST_DATABASE_URL` (the Compose database), never `DATABASE_URL`.

## Run the API

The service is meant to run locally: it shows the whole path working and can be reproduced, but no public instance is kept running. It serves the configuration chosen by the measurements (vector search over `sections__voyage-4-large`, 8 chunks, Claude Haiku 5.5), so it needs the index above plus `ANTHROPIC_API_KEY` and `VOYAGE_API_KEY`.

It connects as a read-only role, never as the index owner. Create the role once, with a password of your choice in `.env` as `READER_DB_PASSWORD`:

```bash
uv run python -m tariff_classifier.ingestion create-reader   # writes to DATABASE_URL: SELECT on rag only
```

Then add the role's URL to `.env` as `READER_DATABASE_URL`. On Supabase's session pooler the user name carries the project reference: `postgresql://classifier_reader.<project-ref>:<password>@<pooler-host>:5432/postgres`. The API refuses to start if this connection could write.

```bash
uv run uvicorn tariff_classifier.api.app:app   # http://127.0.0.1:8000, docs at /docs
```

| Endpoint | Returns |
| :---- | :---- |
| `POST /classify` with `{"description": "..."}` (3 to 4,000 characters) | 200 with `code` (or `abstained` and `abstain_reason`), the HTS line and its general duty rate, citations with the passages retrieved from each ruling, `cost_usd` and `latency_ms`. An abstention is a 200: the provider answered |
| `GET /health` | 200 with the collection and its build time if the database answers; 503 otherwise. It never calls a paid provider |

| Failure | Client gets |
| :---- | :---- |
| Description too short or too long, or not JSON | 422 `{"error": "invalid_request", ...}`, without echoing the text |
| More than 10 questions a minute from one client, or 200 a day in total (`API_RATE_PER_MINUTE`, `API_DAILY_QUESTIONS`) | 429 `{"error": "rate_limited"}` with `Retry-After` |
| Database, embedding or model provider down, timing out or rate limited | 503 `{"error": "unavailable"}` |
| Anything else | 500 `{"error": "internal_error", "request_id": ...}` |

Logs hold the request id, status, outcome, cost, latency and the description's length, never its text; errors are logged as an exception class only. The 200, 503 and 500 answers from `/classify` carry an `X-Request-ID` header that matches the log line.

Example with an invented product (not from the evaluation sets), recorded at the end of stage 8:

```bash
curl -s -X POST http://127.0.0.1:8000/classify -H "Content-Type: application/json" \
  -d '{"description": "Wireless in-ear headphones sold as a pair with a charging case. Each earbud has a small speaker driver, a microphone for phone calls and a Bluetooth 5.3 radio; they play music and take calls from a paired smartphone."}'
```

```json
{
  "request_id": "bffdc4c19aaa4218b67fc16ef069a0cd",
  "code": "8518.30.2000",
  "abstained": false,
  "abstain_reason": null,
  "hts": {
    "description": "Microphones and stands therefor; loudspeakers, [...]; headphones and earphones, whether or not combined with a microphone, [...] > Headphones and earphones, whether or not combined with a microphone, and sets consisting of a microphone and one or more loudspeakers: > Other",
    "general_rate": "Free"
  },
  "citations": [],
  "cost_usd": 0.00090598,
  "latency_ms": 5734
}
```

The citation list is empty here: citations are kept only when the cited ruling was among the retrieved chunks, and this answer cited none that were. The example is shown as it came back, not picked.

### Try it without keys

```bash
uv run pytest tests/unit/api   # the API with a fake model, search and database: success, abstention, every failure, limits
```

CI also runs `tests/integration/test_api.py`: a small collection with fake embeddings in the Compose Postgres, the real `create-reader` role, and `POST /classify` and `GET /health` against that database through the pool.

### Reproduce it with your own keys

1. `uv sync` and `cp .env.example .env`; a free Supabase project with `vector` enabled (see [Building the search index](#building-the-search-index)) as `DATABASE_URL`.
2. `uv run python -m tariff_classifier.sources fetch-hts`. It takes the current HTS revision, which may differ from the one used here.
3. `uv run python -m tariff_classifier.ingestion fetch-rulings`: downloads the 260 index candidates listed in `data/manifest/rulings.csv` (the build then refuses 4 for personal data, leaving 256), one request per second (about 5 minutes), and reports any whose metadata differs from the manifest.
4. `uv run python -m tariff_classifier.ingestion build --chunking sections --embedding voyage-4-large --yes`. Voyage's first 200M tokens are free and the index uses about 0.3M, but the account needs a payment method on file, or it is limited to 3 requests a minute. Keys from voyageai.com (rather than MongoDB Atlas) also need `VOYAGE_BASE_URL=https://api.voyageai.com/v1`.
5. `READER_DB_PASSWORD` in `.env`, then `ingestion create-reader`, then `READER_DATABASE_URL` in `.env` (above).
6. `uv run uvicorn tariff_classifier.api.app:app` and a `curl` like the example.
7. Optional: `uv run python -m tariff_classifier.evaluation run --classifier rag-vector --collection sections__voyage-4-large` on dev, to compare with the published numbers.

`git diff data/manifest` afterwards shows how your copy differs from the published one (HTS revision, index counts and hashes). What was verified where: step 3 was run by the author into an empty folder (260 fetched, 0 not found, 0 with metadata different from the manifest); steps 4 to 6 are covered in CI by the integration test above with fake embeddings and a fake model; nobody has run the whole path with real keys on a fresh machine.

### Evaluations in CI

[`.github/workflows/evals.yml`](.github/workflows/evals.yml) holds two jobs that need keys and the hosted index:

- **Retrieval gate**, on pull requests that touch the search code or the dev set: `evaluation retrieval-gate` searches the 55 dev cases and fails if hit@8 falls more than 1 case below the published 46/50. It costs a fraction of a cent (55 query embeddings) and writes its result to the job summary.
- **Weekly dev run**: downloads the HTS, runs `rag-vector` on dev, compares it with the stage-6 run (McNemar) in the job summary and uploads the run folder as an artifact. It never commits and never fails on accuracy; it is a report (about $0.04).

The test set never runs in CI: `evaluation run --set test` refuses when `GITHUB_ACTIONS=true` (rule 9).

This repository configures no GitHub secrets, so both jobs print a warning and skip their paid steps, and the weekly schedule is commented out. To run them on a fork, add the repository secrets `READER_DATABASE_URL` (the read-only role, never the owner's URL), `VOYAGE_API_KEY`, `ANTHROPIC_API_KEY` and optionally `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL`, then uncomment the schedule. GitHub disables scheduled workflows after 60 days without repository activity.

## Use it from an MCP client (stage 11)

The same service also runs as a local [MCP](https://modelcontextprotocol.io) server, so an MCP client such as Claude Code or Claude Desktop can use it. The client starts the server and talks to it over stdio, so no port is opened. Every tool is read-only.

| Tool | Does | Paid call |
| :---- | :---- | :---- |
| `classify(description)` | The answer `POST /classify` gives: the code or an abstention, the HTS line and duty rate, and the cited rulings with their retrieved passages | Claude Haiku 5.5 plus one query embedding (about $0.0007) |
| `search(query)` | The 8 closest passages from the index (rulings and HTS lines), the agent's `search` tool | One Voyage query embedding |
| `hts_lookup(code)` | The HTS chapter 85 lines under a 4- to 10-digit prefix, with duty rates | None (local HTS file) |
| `get_ruling(number)` | Every passage of one indexed ruling | None (database read) |

`classify` gives the measured answer. The other three let the client's own model do the research, but that model's accuracy has not been measured here. Unlike in the agent, `get_ruling` serves any ruling in the index, not only ones that an earlier search returned. An MCP session has no question boundary, and every indexed ruling is public and redacted. The evaluation rulings are never in the index.

The server needs the same setup as the API: the index, the read-only role and, in `.env`, `READER_DATABASE_URL`, `ANTHROPIC_API_KEY` and `VOYAGE_API_KEY`. The client runs the server from the repository folder, and the server reads `.env` there, so no key goes into the client's configuration.

Claude Code:

```bash
claude mcp add tariff-classifier -- uv --directory /path/to/this/repo run python -m tariff_classifier.mcp_server
```

Claude Desktop (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "tariff-classifier": {
      "command": "uv",
      "args": ["--directory", "/path/to/this/repo", "run", "python", "-m", "tariff_classifier.mcp_server"]
    }
  }
}
```

Keep keys in `.env`. Do not pass them with `claude mcp add -e` or an `env` block: the client would store them in its own configuration file. `.mcp.json` is gitignored so that a project-scoped configuration is not committed by mistake.

`search` and `classify` share the API's limits (`API_RATE_PER_MINUTE` per tool, `API_DAILY_QUESTIONS` in total). The counts live in the server process, as in the API: restarting the server, or running several clients that each start their own server, starts new counts, so the daily limit is not a spending ceiling. Failures reach the client as `unavailable: try again later` or `internal error (request id ...)`. The server's log, on stderr, holds the exception class and the request id, never the message, the description or the query. Libraries' INFO lines are kept off stderr, because Voyage logs a provider's error detail at that level. Stdout carries only the protocol. With Langfuse configured, `classify` is traced like an API request, and a failed step is recorded with its exception class only.

Checked at the end of stage 11 with a real client: Claude Code in non-interactive mode, run with a temporary MCP configuration that held no keys and with Claude Haiku as the client's model. The tool calls and results, shortened:

```text
classify(description="A cordless electric kettle, 1.7 l, 2200 W, with a detachable power base.")
  → code 8516.71.0080 (Other electrothermic appliances > Coffee or tea makers > Other),
    general rate 3.7%, citations [], cost_usd 0.00049, latency_ms 7203
search(query="cordless electric kettle")
  → 8 passages, all HTS lines (8516.71.0080, 8516.71.0060, ...): the index has no kettle ruling
search(query="wireless earbuds with charging case")
  → 8 passages from rulings N360577, N356495, N359291, ...
get_ruling(number="N360577")
  → its 3 passages (description, analysis, holding), requester redacted; holding 8517.62.0090
```

Before those calls, a description that a shell had cut to one character came back as `description must have 3 to 4000 characters`, and the client reported it rather than guessing.

Without keys, `uv run pytest tests/unit/mcp_server` runs the four tools through an in-memory MCP client and a real stdio session over a fake service. CI also runs `tests/integration/test_mcp_server.py` against the Compose Postgres through the read-only role.

## Roadmap

Each stage ends with something working. No improvement is accepted without a number in the results table.

| # | Stage | Measures |
| :---- | :---- | :---- |
| 0 ✅ | Product definition, architecture, repository skeleton and CI | — |
| 1 ✅ | Download chapter rulings and the HTS, recording source and date of each file | Collection funnel, coverage per heading |
| 2 ✅ | Hold out dev and test sets (50 + 50 rulings, plus 10 out-of-scope cases) | Candidate funnel, cases per heading |
| 3 ✅ | Evaluation harness, with two trivial floors | Accuracy at 4, 6 and 8 digits, abstention, cost, latency |
| 4 ✅ | **Baseline:** LLM only (Claude Haiku 5.5), no retrieval, via LangChain, traced in Langfuse | Baseline, cost, latency |
| 5 ✅ | Ingestion pipeline: extract, split by document structure, embed | Chunks per section, rulings refused for personal data |
| 6 ✅ | Vector RAG, comparing 2 embedding models and 2 chunking strategies | Retrieval hit@k and MRR, accuracy, cost, citation quality |
| 7 ✅ | Hybrid search and reranking | Seven search variants paired against the vector search; accuracy of the finalist |
| 8 ✅ | FastAPI service, failure handling, evals in GitHub Actions | Cost and latency per question |
| 9 ✅ | LangChain agent with 3 tools | Does the agent beat the chain? Process adherence (searched, verified the code, rulings grounded) |
| 10 ✅ | Second model provider: Claude vs. two open-weight model families (Nemotron, Qwen) via NVIDIA | Accuracy, tokens and latency per question |
| 11 ✅ | MCP server exposing the tools | Works in an MCP client |
| 12 ✅ | Static demo, GIF and write-up | — |

## Results

Filled in as each stage is measured. Choices within a stage are compared on the dev set; each row reports the test set once. Each number is shown with its 95% confidence interval.

| Version | Acc. 4-digit | Acc. 6-digit | Acc. 8-digit | Correct citation | Abstention rate | Cost / question | Latency / question |
| :---- | :----: | :----: | :----: | :----: | :----: | :----: | :----: |
| Always abstain (floor) | 0% [0–7.1] | 0% [0–7.1] | 0% [0–7.1] | — | 100% | $0 | < 1 ms |
| Most common code, 8518.90.8100 (floor) | 2% [0.4–10.5] | 2% [0.4–10.5] | 2% [0.4–10.5] | — | 0% | $0 | < 1 ms |
| LLM only, Claude Haiku 5.5 (baseline) | 46% [33.0–59.6] | 42% [29.4–55.8] | 32% [20.8–45.8] | — | 42% | $0.0004 | 4.5 s median, 6.5 s p95 |
| Vector RAG: sections, voyage-4-large, 8 chunks (stage 6) | 80% [67.0–88.8] | 78% [64.8–87.2] | 74% [60.4–84.1] | 50% [36.6–63.4] | 6% | $0.0008 | 5.0 s median, 7.8 s p95 |
| Hybrid search + Voyage rerank (stage 7) | not run on test: no gain on dev (see below) | | | | | | |
| Vector RAG via the API (stage 8), **dev** | 84% [71.5–91.7] | 80% [67.0–88.8] | 76% [62.6–85.7] | 48% [34.8–61.5] | 8% | $0.0007 | 4.0 s median, 6.8 s p95 |
| Agent with 3 tools (stage 9), **dev** | 88% [76.2–94.4] | 86% [73.8–93.0] | 82% [69.2–90.2] | 50% [36.6–63.4] | 2% | $0.0032 | 8.9 s median, 18.1 s p95 |
| Agent with tools, test | not run: no significant gain on dev (see the agent section) | | | | | | |
| Vector RAG, Qwen4 35B-A3B via NVIDIA (stage 10), **dev** | 84% [71.5–91.7] | 82% [69.2–90.2] | 76% [62.6–85.7] | 50% [36.6–63.4] | 4% | $0.00002 | 15.5 s median, 129 s p95 |
| Vector RAG, Nemotron 3.5 Lightning 30B-A3B via NVIDIA (stage 10), **dev** | 78% [64.8–87.2] | 78% [64.8–87.2] | 70% [56.2–80.9] | 46% [33.0–59.6] | 2% | $0.00002 | 42.9 s median, 87.1 s p95 |
| Other models, test | not run: neither beats Haiku on dev (see the stage-10 section) | | | | | | |

The stage-8 row is on **dev**, not test: it checks that the service serves the measured system, not a new configuration (rule 9). The `rag-api` classifier sends each dev case through the real app (validation, serialization, error handling, the pool on the read-only role) in process. Against the stage-6 `rag-vector` dev run (82% at 6 digits), it answered 1 case more and 2 cases fewer correctly: 80%, McNemar p = 1.0, the run-to-run noise of the model. The same day the retrieval gate, on the read-only role, matched the published search exactly (hit@8 46/50, MRR 0.702).

### How the numbers are measured

```bash
uv run python -m tariff_classifier.evaluation run --classifier most-common          # dev set
uv run python -m tariff_classifier.evaluation run --classifier most-common --set test
uv run python -m tariff_classifier.evaluation report RUN_ID                         # recompute from the files
uv run python -m tariff_classifier.evaluation compare RUN_A RUN_B                   # paired, case by case
```

- **Accuracy at 4, 6 and 8 digits** counts all 50 in-scope cases of a set. A correct answer must have at least that many digits and agree up to them; an abstention, a shorter code or a failed call counts as wrong. A system therefore cannot look better by answering less. Abstention rate and accuracy on answered cases are reported beside it.
- **Out-of-scope cases** (5 per set) are right only when the system abstains. Both floors show why this is measured separately: "always abstain" gets 5 of 5 and "most common code" gets 0 of 5.
- **Evidence in the index:** 6-digit accuracy is also split by how many rulings of the case's heading stay in the index (0, 1–4, 5 or more), to show whether the system only succeeds where a precedent exists.
- **Uncertainty:** with 50 cases, a 95% Wilson interval is about ±14 points around 50%. Two configurations are therefore compared on the same cases with an exact McNemar test, which counts only the cases where they disagree and detects much smaller differences than comparing two intervals.
- **Traceability:** every run is committed in [`evals/runs/`](evals/runs/) with its predictions (ids and codes only), its metrics, the commit of the code and the SHA-256 of the set it used. A run on the test set is refused if the code has uncommitted changes.
- **Abstain reasons:** a classifier says why it gave no code: `out_of_scope` (the product is not in chapter 85), `invalid_code` (the model named a code the HTS does not have), `refused` or `unparsable`. The report counts them for in-scope and out-of-scope cases. An out-of-scope case is right whenever no code comes out, since that is what a user gets; the counts show when that happened for another reason than the model saying "not chapter 85".
- **Cost** is computed from the token counts the provider reports, at the list price recorded in the run's configuration; an answer that was billed but abstained still counts its cost.
- **The floors:** "most common code" always answers the code most frequent among the rulings left in the index. It scores 1 of 50, which shows that no single code dominates the evaluation sets.
- **The LLM-only baseline** beats the most-common floor on every level (McNemar p < 0.001 at 4, 6 and 8 digits). When it gives a valid code it is usually right (72% at 6 digits on test), but 20 of its 21 in-scope abstentions on test are codes the HTS does not have. On the dev set, 8 of 15 such codes had the right first 6 digits, and some were lines from older HTS editions (8539.50, split in 2022). Without retrieval the model knows the product but not the current schedule; that is what retrieval has to fix. On the dev set it scored 48% [34.8–61.5] at 6 digits.
- **Correct citation** counts the in-scope cases (all 50, like accuracy) whose answer is correct at 6 digits and cites at least one ruling whose own code agrees at 6 digits. Citation precision, reported by the run, is the share of all citations whose ruling agrees with the answered code. Citations are kept only if they name a ruling that was actually retrieved for that question.
- **Vector RAG (stage 6)** retrieves the 8 chunks nearest to the description and gives them to the same model as the baseline, as evidence in a delimited data block. On test it beats the LLM-only baseline at every level (6 digits: 19 cases gained, 1 lost, McNemar p < 0.0001). In-scope abstention falls from 42% to 6%: with the current HTS lines in front of it, the model stops inventing codes. Every citation it gives is checked: 39 of 41 name a ruling that assigns the answered code. 14 of its 39 correct answers cite no ruling. The prompt asks for no citation when no ruling supports the code, and on dev, where retrieval was measured, 15 of the 23 coded answers without a citation had an HTS line as their first matching chunk. On the dev set, where the configuration was chosen, it scored 82% [69.2–90.2] at 6 digits against 48% for the baseline.
- **Hybrid search and reranking (stage 7)** did not beat the vector search. The finalist, hybrid search reranked by Voyage `rerank-3`, scored exactly what vector RAG scored on dev: 82% [69.2–90.2] at 6 digits, 2 cases gained and 2 lost (McNemar p = 1.0). It cost 2.7 times more ($0.0019 against $0.0007 per question) and was slower (6.0 s against 4.7 s median). Vector RAG stays, and the test set was not run: it only reports a configuration that was chosen (see "Retrieval variants on dev" below).
- **The search index (stage 5)** holds 256 NY chapter 85 rulings (252 description, 144 analysis and 255 holding chunks) and the 982 current HTS chapter 85 lines: 1,633 chunks embedded with `nemotron-3.5-embed-1b` in about 2.5 minutes, at no cost. Four rulings were left out for possible personal data, and none of the 118 excluded rulings is in it. Its inputs, counts and ruling numbers are in [`data/manifest/index_sections__nemotron-3.5-embed-1b.json`](data/manifest/index_sections__nemotron-3.5-embed-1b.json).

### Retrieval on dev (stage 6)

Before any LLM call, the search alone is measured on the 50 in-scope dev cases: is a chunk whose codes match the expected code at 6 digits among the first k results? Four collections (two chunking strategies × two embedding models) are searched over all chunks or over ruling chunks only. The rule fixed before measuring: rank by hit@8 (8 chunks go into the prompt), then MRR@10, then hit@1; the runner-up is a finalist only if it is within 1 case on hit@8.

```bash
uv run python -m tariff_classifier.evaluation retrieval --collection sections__voyage-4-large --sources all
uv run python -m tariff_classifier.evaluation retrieval-rank
```

| Collection | Sources | hit@1 | hit@5 | hit@8 | hit@10 | MRR@10 | hit@5, 4-digit |
| :---- | :---- | :----: | :----: | :----: | :----: | :----: | :----: |
| **sections, voyage-4-large** (finalist) | all | 58% | 88% | **92% [81.2–96.8]** | 92% | 0.702 | 92% |
| windows, voyage-4-large | all | 56% | 84% | 86% [73.8–93.0] | 86% | 0.662 | 90% |
| sections, nemotron-3.5-embed-1b | all | 60% | 84% | 84% [71.5–91.7] | 84% | 0.688 | 88% |
| windows, nemotron-3.5-embed-1b | all | 50% | 72% | 80% [67.0–88.8] | 80% | 0.594 | 78% |
| sections, voyage-4-large | rulings | 50% | 70% | 74% [60.4–84.1] | 76% | 0.586 | 84% |
| windows, voyage-4-large | rulings | 48% | 68% | 72% [58.3–82.5] | 72% | 0.556 | 84% |
| sections, nemotron-3.5-embed-1b | rulings | 54% | 70% | 70% [56.2–80.9] | 70% | 0.610 | 88% |
| windows, nemotron-3.5-embed-1b | rulings | 54% | 64% | 70% [56.2–80.9] | 70% | 0.590 | 80% |

- **HTS lines matter most.** Searching rulings and HTS lines together raises hit@8 by 10 to 18 points in every collection. The two cases whose heading has no ruling left in the index can only be found through an HTS line.
- **Neither source crowds out the other.** In the finalist, the first matching chunk in the top 8 is a ruling in 29 cases and an HTS line in 17, although HTS lines are much shorter than ruling chunks (30–80 tokens against up to 400).
- **Splitting by section beats fixed windows** with both embedding models, and voyage-4-large beats nemotron-3.5-embed-1b at hit@8 with both chunkings. With 50 cases these gaps (4 to 8 points) sit inside each other's intervals: the ranking is a reasoned choice, not a proven difference.
- **One finalist.** The runner-up is 3 cases behind on hit@8, so only `sections__voyage-4-large` over all sources goes on to the LLM run. Each result, with its collection's input hash and the code commit, is in [`evals/retrieval/`](evals/retrieval/).

### Retrieval variants on dev (stage 7)

Stage 7 adds two ways to search and two rerankers to the stage 6 finalist, `sections__voyage-4-large` over all sources, and measures every combination the same way: the search alone, on the 50 in-scope dev cases, all on the same commit.

- **Full-text search:** Postgres `tsvector` (english configuration, so "chargers" matches "charger"), with the question's words joined by OR and ranked by `ts_rank_cd`.
- **Hybrid search:** the vector and full-text rankings (50 chunks each) fused by reciprocal rank fusion, k = 60.
- **Reranking:** the first search returns 30 chunks and a reranker, which reads the question and each chunk together, keeps the best. NVIDIA `nemotron-3.5-rerank-1b` (free trial) and Voyage `rerank-3` (through MongoDB Atlas).

The method, fixed before any number was seen:

1. Rank the variants as in stage 6 (hit@8, then MRR@10, then hit@1).
2. A single finalist: the best variant strictly above the vector search. One finalist means one LLM comparison, so no correction for multiple tests is needed.
3. Run the classifier on the finalist on dev and compare it with vector RAG by McNemar. It replaces vector RAG only if it wins at 6 digits with p < 0.05. Only then would it run once on test.
4. State in advance what 50 cases can detect. Vector RAG gets 41 of 50 right at 6 digits, so at most 9 cases can be gained. With an exact two-sided McNemar test, 5 gained and 0 lost gives p = 0.063; 6 to 0 gives p = 0.031; 7 to 1 gives p = 0.070; 8 to 1 gives p = 0.039. Only a gain of at least 6 cases with no loss could show.

```bash
uv run python -m tariff_classifier.ingestion apply-schema   # adds the full-text column; no re-embedding
uv run python -m tariff_classifier.evaluation retrieval --collection sections__voyage-4-large --search hybrid --rerank voyage
uv run python -m tariff_classifier.evaluation retrieval-rank --variants --collection sections__voyage-4-large
uv run python -m tariff_classifier.evaluation retrieval-compare --collection sections__voyage-4-large vector hybrid+voyage
```

| Variant | hit@1 | hit@5 | hit@8 | hit@10 | MRR@10 | Rank vs. vector, case by case: up / down (sign test p) |
| :---- | :----: | :----: | :----: | :----: | :----: | :---- |
| **hybrid + Voyage rerank** (finalist) | 60% | 86% | **92% [81.2–96.8]** | 94% | 0.714 | 10 / 10 (p = 1.0) |
| vector (stage 6) | 58% | 88% | 92% [81.2–96.8] | 92% | 0.702 | — |
| vector + Voyage rerank | 60% | 86% | 90% [78.6–95.7] | 92% | 0.705 | 8 / 11 (p = 0.65) |
| hybrid + NVIDIA rerank | 44% | 82% | 88% [76.2–94.4] | 90% | 0.594 | 6 / 17 (p = 0.035) |
| hybrid | 48% | 76% | 88% [76.2–94.4] | 90% | 0.589 | 10 / 20 (p = 0.099) |
| vector + NVIDIA rerank | 42% | 76% | 88% [76.2–94.4] | 88% | 0.555 | 8 / 20 (p = 0.036) |
| full-text only | 14% | 34% | 42% [29.4–55.8] | 44% | 0.231 | 3 / 38 (p < 0.0001) |

- **Words alone find little.** Full-text search finds the right code in the top 8 for 21 cases, never through an HTS line. Two causes are likely and were not separated: product descriptions and the schedule's wording rarely share exact words, and `ts_rank_cd` (without length normalisation) favours long ruling chunks that share more of a 10-to-40-word question than a short HTS line can. Normalising by length is an untested alternative. Fused with the vector search, it pulls weak chunks up and moves the right chunk down in 20 cases and up in only 10.
- **The NVIDIA reranker made the order worse**, with and without hybrid search (2.5 to 3 cases down for each one up, p ≈ 0.035). The Voyage reranker repaired what hybrid search lost, but no more: against the vector search, the same cases are in the top 8, and 10 move up while 10 move down.
- **The finalist was chosen by a margin of noise.** `hybrid+voyage` is above the vector search only on MRR, by 0.012. An earlier, discarded measurement of the same vector search (on the commit before the NVIDIA model fix) gave 0.712 instead of 0.702, because query embeddings vary slightly between calls. The rule still sent it to the LLM run, which found no difference (above). Changing the rule after seeing the numbers would have defeated its purpose.
- Every result, with the reranker model, the fusion settings and the commit, is in [`evals/retrieval/variants/`](evals/retrieval/variants/); the finalist's run is [`evals/runs/20261216-004129-rag-vector-dev/`](evals/runs/20261216-004129-rag-vector-dev/).

### The agent (stage 9)

The chain always does the same thing: search once, put 8 passages in the prompt, answer. In 5 of its 9 errors on dev the right code was already among the passages, and in the other 4 it was not found at all. An agent can search again with other words, check a code in the schedule, or read a whole ruling before answering. Stage 9 asks whether that pays for itself.

`rag-agent` is a LangChain `create_agent` loop on the same model (Claude Haiku 5.5, same effort and output limit) with three read-only tools:

| Tool | Input | Returns |
| :---- | :---- | :---- |
| `search` | a product description (1 to 1,000 characters) | the 8 closest passages from the chosen search (vector, `sections__voyage-4-large`, all sources) |
| `hts_lookup` | a chapter 85 code prefix, 4 to 10 digits | the HTS lines under it (code, description, general duty rate), at most 40 |
| `get_ruling` | a ruling number | every passage of that ruling, but only if an earlier search in the same question returned it |

**Limits.** At most 8 model calls per question, the final answer included; when they run out, the question abstains with `step_limit`. At most 10 tool calls; past that, a tool answers "tool budget used: give your final answer now" and the model still gets to answer. The final answer uses the chain's schema, through the API's native structured output, and goes through the same checks: the code must exist in the HTS, and citations are kept only if a tool returned that ruling.

**Process adherence, not tool-choice accuracy.** There are no labels saying which tool was right for a question, and writing them would mean guessing a "correct" path that the scores then reward. Instead each run records the steps of every question and checks three rules a careful classifier would follow, over the in-scope questions it answered:

- **searched:** it called `search` at least once;
- **verified the code:** an `hts_lookup` prefix of at least 4 digits is a prefix of the final code;
- **rulings grounded:** it never asked for a ruling it had not found (no refused `get_ruling`).

The report also shows model and tool calls per question (mean and p95) and how often each tool was used.

**Decision rule, fixed before the first run.** The agent replaces the chain only if, on dev, it is better at 6 digits by McNemar p < 0.05 **and** gets more cases right than it loses, against the stage-6 `rag-vector` dev run (82%, 41/50). At most 3 dev runs, the last being the one that decides; between runs only the agent prompt, the tool descriptions and output formats, and code defects may change. The test set runs only if the agent wins.

**Results on dev.** Two runs, the second deciding (the third allowed run was not needed: no prompt change could plausibly reach the bar, and more tries would fit the dev set).

| | Chain (stage 6) | Agent, run 1 | Agent, run 2 |
| :---- | :----: | :----: | :----: |
| Accuracy at 6 digits | 82% (41/50) | 82% (41/50) | 86% (43/50) |
| Accuracy at 8 digits | 78% | 78% | 82% |
| Out-of-scope cases abstained | 4/5 | 4/5 | 3/5 |
| Citation precision | 100% | 100% | 95% |
| Searched / verified the code / rulings grounded | — | 100% / 79% / 100% | 100% / 100% / 100% |
| Model calls per question, mean (p95) | 1 | 3.0 (6) | 4.0 (7) |
| Tool use: search / hts_lookup / get_ruling | — | 110 / 55 / 0 | 140 / 66 / 3 |
| Cost per question | $0.0007 | $0.0022 | $0.0032 |
| Latency, median | 4.7 s | 7.7 s | 8.9 s |
| Against the chain at 6 digits (gained / lost, McNemar) | — | 3 / 3, p = 1.0 | 4 / 2, p = 0.69 |

- **The agent fixes the cases it was built for.** The three chain errors with the right code already retrieved but not chosen were right in both runs: the agent compared the lines under the heading with `hts_lookup`. In run 2 a new search with other words also found one of the four codes the single search never retrieves.
- **More steps also undo right answers.** In run 1 the agent searched up to four times and in two cases moved from heading 8537.10, which the chain had right at 6 digits, to a residual provision (8543.70.9860, "other"). Run 1 also looked up codes from memory before any search (about 20 questions) and never read a ruling.
- **Run 2 changed the prompt only:** search first, look up only codes seen in the evidence, prefer the most specific heading over residual ones, and check the exact final code. Process adherence went to 100% on all three rules, accuracy rose by 2 cases, and one of the two losses remained. One more out-of-scope product received a chapter 85 code.
- **Hashes in the run files.** Both runs record `tools_sha256` `03cb887cdabc`, computed from the tools' names and descriptions. After the stage-9 review, the hash also covers the argument schemas, so the same tools now hash to `925c931433e4`. What the model receives did not change: the tool definitions sent to Anthropic are byte-identical at the runs' commit and today. Only the formula changed, so `--resume` of these two finished runs would be refused.
- **Decision: the chain stays.** +4 points with 4 gained and 2 lost is p = 0.69, far from the bar (about 7 gained against at most 1 lost), and it costs 4.6 times as much per question with nearly twice the latency. The test set was not run (rule 9). In these two runs, the steps of tools asked for in the same turn were recorded in the order they finished, and a `get_ruling` could be served if its search finished first (run 1 read no ruling; run 2 read 3, each in a turn after a search). Both were fixed after the runs; the scores do not depend on step order. The runs are [`evals/runs/20261216-141542-rag-agent-dev/`](evals/runs/20261216-141542-rag-agent-dev/) and [`evals/runs/20261216-142750-rag-agent-dev/`](evals/runs/20261216-142750-rag-agent-dev/).

## Other models (stage 10)

Every number so far comes from one model, Claude Haiku 5.5. Stage 10 asks whether the chosen system (vector RAG, `sections__voyage-4-large`, 8 passages, the same prompt and checks) depends on that model: the same pipeline is run with two open-weight models from other makers, and the comparison shows accuracy, tokens and latency per question.

**Why NVIDIA and not OpenAI.** The project had no OpenAI account or key, and MongoDB Atlas (used for Voyage embeddings) offers embedding and rerank models only, no chat models. NVIDIA's API catalog serves open-weight chat models on the free trial key the project already uses for embeddings. Its API follows OpenAI's format, so adding OpenAI later means a catalog entry, a new provider name with its key check, and a `ChatOpenAI` builder; reading the answer, its stop reason and its tokens already works for that format.

**The models.** Two families, from two makers, of a size close to Haiku's tier, both checked with one live call before planning (stop reason, valid JSON for the answer schema, usage counts):

| Catalog id | Maker | Notes |
| :---- | :---- | :---- |
| `claude-haiku-5-5` (default) | Anthropic | the measured system since stage 6 |
| `nvidia/nemotron-3.5-lightning-30b-a3b` | NVIDIA | open weights, mixture of experts (3B active), reasoning model |
| `qwen/qwen4-35b-a3b` | Alibaba (Qwen) | open weights, mixture of experts (3B active), reasoning model |

```bash
uv run python -m tariff_classifier.evaluation run --classifier rag-vector \
  --collection sections__voyage-4-large --model qwen/qwen4-35b-a3b   # needs NVIDIA_API_KEY
```

**The free trial records what it is sent.** NVIDIA's trial terms allow it to keep inputs and outputs. Only public text goes there: the product descriptions of the dev set and passages of public CBP rulings, with requesters already redacted at ingestion. Trial models can also be retired without notice (HTTP 410, seen twice in earlier stages); a model retired in the middle of its run leaves the comparison rather than being swapped.

**Limits for free models.** They are reasoning models and spend many output tokens before answering (about 1,200 to 1,700 in the probe), so they get 16,384 output tokens, a 300 s timeout and no retries: a cut answer would count as an abstention for a reason that is not the model's choice, and a retry would hide how often the trial endpoint fails. Haiku keeps its configuration from stage 6, so its run configuration is byte for byte the same as before.

**Tokens per question.** Runs now record input and output tokens per question, and the report shows their means. Tokenizers differ, so the counts compare runs of one model, not models with each other; the trial price is $0, so their cost per question is only the Voyage query embedding (about $0.00002) and says nothing about the models. Latency is comparable but includes the shared trial endpoint's load.

**Decision rule, fixed before the runs.** One dev run per model. A model replaces Haiku only if, on dev, it is better at 6 digits by McNemar p < 0.05 **and** gets more cases right than it loses, against the stage-6 `rag-vector` dev run (82%, 41/50). A new Haiku run with the current code gives its tokens and latency; it does not move the reference. The test set runs only for a model that wins.

**Results on dev.** One run per model, all 55 questions answered with no errors.

| | Haiku 5.5 (stage 6) | Haiku 5.5 (new run) | Qwen4 35B-A3B | Nemotron 3.5 Lightning 30B-A3B |
| :---- | :----: | :----: | :----: | :----: |
| Accuracy at 6 digits | 82% (41/50) | 82% (41/50) | 82% (41/50) | 78% (39/50) |
| Accuracy at 4 / 8 digits | 86% / 78% | 86% / 78% | 84% / 76% | 78% / 70% |
| In-scope abstentions | 2 | 2 | 2 (both cut at 16,384 tokens) | 1 (invented code) |
| Out-of-scope cases abstained | 4/5 | 4/5 | 3/5 | 3/5 |
| Citation precision | 100% | 100% | 95% | 94% |
| Tokens per question, input / output | — | 3,593 / 682 | 2,393 / 3,340 | 2,364 / 3,728 |
| Latency, median (p95) | 4.7 s | 4.2 s (8.2 s) | 15.5 s (129 s) | 42.9 s (87 s) |
| Cost per question | $0.0007 | $0.0007 | $0.00002 (query embedding only) | $0.00002 (query embedding only) |
| Against the stage-6 run at 6 digits (gained / lost, McNemar) | — | 1 / 1, p = 1.0 | 3 / 3, p = 1.0 | 2 / 4, p = 0.69 |

- **Decision: Haiku stays.** Neither open-weight model is better at 6 digits (Qwen ties, Nemotron is 2 cases lower), so the test set was not run (rule 9).
- **The system does not hinge on Claude.** With the same retrieval, prompt and checks, a free 3B-active open-weight model reaches the same 6-digit accuracy. The retrieval and the validation carry most of the result; the model matters more for the edges: both open models gave a chapter 85 code to one more out-of-scope product, and cited a few rulings that do not support their code.
- **What the free models cost instead is time and tokens.** They reason before answering: about 5 times Haiku's output tokens, 3.7 to 10 times its median latency, and a long tail on the shared trial endpoint (one Qwen call took over two minutes). Two Qwen answers used the whole 16,384-token budget and were cut, so they count as abstentions.
- Input token counts differ for the same prompts (3,593 against about 2,380): the tokenizers differ, which is why tokens compare runs of one model only.
- The new Haiku run matched the stage-6 run (82%, 1 gained and 1 lost), the run-to-run noise against which the other two differences should be read. The runs are [`evals/runs/20261216-164818-rag-vector-dev/`](evals/runs/20261216-164818-rag-vector-dev/), [`evals/runs/20261216-164827-rag-vector-dev/`](evals/runs/20261216-164827-rag-vector-dev/) (Qwen) and [`evals/runs/20261216-164833-rag-vector-dev/`](evals/runs/20261216-164833-rag-vector-dev/) (Nemotron).

## Design decisions

| Decision | Alternatives considered | Why |
| :---- | :---- | :---- |
| US data in v1; headline metric at 6 digits | Brazil (NCM) from the start; US with NCM mapping | Structured English data with ready-made ground truth. 6 digits is the Harmonized System, shared by 200+ countries, so results transfer to the NCM |
| Classification is the core task; duty rate is a complement; restrictions are out | Answer rates and restrictions too | The product promises exactly what the evaluation measures |
| Abstention measured alongside accuracy | Accuracy only | Saying "not found" is a feature. Without coverage, accuracy can be inflated by answering less |
| Own domain types and use case; LangChain interfaces (`BaseChatModel`, `BaseRetriever`) for model and retrieval; own `Protocol` only where LangChain has none | LangChain everywhere; pure ports and adapters | Decouples where it matters without re-wrapping abstractions that are already swappable |
| Fixed chain before agent | Start with an agent | Predictable steps do not need an agent; an agent must earn its cost with numbers |
| uv | pip + requirements.txt, Poetry | Cross-platform lockfile, manages the Python version, much faster in CI |
| Python 3.13 | Newest Python, 3.12 | Newest releases lag in wheels for the AI stack; 3.13 is stable and widely supported |
| Strict mypy | pyright, no type checker | Official Pydantic plugin; strict from day one is cheap, retrofitting it is not |
| ruff | flake8 + black + isort | One fast tool replaces three |
| Three test layers: unit, integration, evals | Everything in pytest | Unit tests are fast and free and run on every PR; evals cost money and are non-deterministic, so they run separately |
| CI integration tests run the real `docker-compose.yml` | GitHub service container | Tests the file users actually run; a broken Compose file fails CI |
| pgvector in Postgres | Qdrant, Azure AI Search | One database for vectors, full-text (hybrid search) and the tariff table; no cloud lock-in |
| psycopg 3 | psycopg2, asyncpg | Driver used by `langchain-postgres`; typed, with async support |
| A dependency enters when it is used | Install the whole stack on day 1 | Every locked dependency has a reason; LangChain arrives in stage 4 |
| API keys as `SecretStr` via `pydantic-settings` | Reading `os.environ` ad hoc | Validated in one place when settings load (a missing value fails immediately with a clear error); keys and the database URL stay out of `repr` and of validation errors |
| Postgres healthcheck over TCP | Default `pg_isready` over the Unix socket | During init the server listens only on the socket, so a socket check reports "ready" before the extension exists |
| `.gitattributes` forcing LF | Git defaults on Windows | Init scripts with CRLF break inside Linux containers |
| Rulings discovered from browser-saved seeds plus citations | Enumerating ruling numbers; bypassing reCAPTCHA | Respects CBP's access control and needs far fewer requests. Citations group similar products, which is the situation RAG faces in real use |
| Raw ruling text out of git; manifest with hashes in git | Version the texts | Rulings contain requesters' names and addresses. The manifest keeps the run reproducible without publishing personal data |
| Rulings from 2025 on, each checked against the schedule of its own year | From 2022; all dates | The schedule changes even within a year (8 codes removed and 17 added in chapter 85 during 2026 alone). A short, checkable period gives trustworthy ground truth, and checking against the ruling's year separates nomenclature changes from extraction errors |
| New York (NY) rulings only | Include Headquarters (HQ) | NY rulings decide one product directly. HQ rulings handle appeals and revocations, with long and less direct texts |
| Tariff codes from the API field, the `TARIFF NO.` line and the holding sentence | API field only | The field is empty in many recent rulings; reading the text recovers them. Combining sources found 2 chapter 85 rulings the field and the header line both missed |
| HTS JSON API and yearly basic editions | The PDF schedule | Structured (code, indent, rates) and identifies its revision; parsing a PDF is fragile |
| httpx | requests, urllib | Typed, explicit timeouts, and `MockTransport` to test without the network |
| 1 request per second, exponential backoff, generic User-Agent | No limit | It is a public server; being polite is a requirement. The User-Agent identifies the project without personal data |
| Separate dev (55) and test (55) sets | One test set | Choosing chunking, embeddings and prompts on the cases that report the result would overfit them. The test set only reports a configuration already chosen |
| The question is CBP's own product description, anonymized | Questions written by hand; the ruling's subject line | Real, detailed descriptions written before the answer. Cutting at the first sign of reasoning keeps the answer out |
| Near-duplicates of a case are excluded from the index (Jaccard ≥ 0.7 over 8-word sequences) | Exclude only the case itself | CBP issues nearly identical rulings for product variants; a twin left in the index hands retrieval the answer |
| Cited precedents stay in the index; revoking and modifying rulings are excluded | Exclude every ruling linked to a case | A precedent on a similar product is the evidence RAG should find in real use. A revocation or modification restates the answer for the same product |
| Out-of-scope cases from chapters 84 and 90 | Unrelated products; no negative cases | Machinery and instruments are easily mistaken for chapter 85 products, so abstention is tested where it is hard |
| Seeded stratified selection, then a recorded human review | Random sample; hand-picked cases | Reproducible and proportional to the corpus. The review catches what the rules miss, and `review.csv` keeps each decision and replacement |
| Rulings with several product codes, or codes missing from today's schedule, are not cases | Keep them | One case, one expected code. A code the schedule no longer has could not pass the check that accepts only existing codes |
| At most 3 cases per requester; one requester's cases stay in one set | Pure proportional sampling | One requester filed 57 of the 247 usable rulings, so without a cap the sets would measure one company's product line. Keeping a requester in one set stops its near-identical products from linking dev to test. Requesters are linked by company-name words only, since shared first names would chain unrelated companies |
| Name words used by 3 or more other requesters are kept, not redacted | Redact every word of the requester's name | Company names reuse product words (audio, cable, power); redacting them would damage the description |
| Own evaluation harness in the repository | Langfuse experiments; Ragas, DeepEval or promptfoo | The metric is an exact match of hierarchical codes, which no framework does better. Kept deterministic, offline and unit-tested, so every number in this table comes from files in the repository |
| An abstention counts as wrong in the headline accuracy | Accuracy on answered cases only; one weighted score | Answering less cannot raise the number. Abstention rate and accuracy on answered cases are shown beside it; a weighted score would need an invented weight |
| A code shorter than the level counts as wrong at that level | Count it as a partial abstention | An answer of 6 digits does not tell an importer the 8-digit tariff line, so it did not answer at 8 digits |
| Wilson 95% intervals on every proportion | Bootstrap; no interval | With 50 cases, differences of a few points are noise, and the interval says so. Wilson is exact to compute, needs no random sampling and behaves well near 0% and 100% |
| Exact McNemar test to compare two runs | Compare two accuracies and their intervals | Both runs answer the same cases, so only the disagreements carry information; the paired test detects much smaller differences |
| Two trivial floors (always abstain, most common code) | No floor | They show what a number means: a system must beat 2% at 4 digits to know anything about chapter 85 |
| Runs committed with the code commit and the set's hash; the test set needs committed code | Keep only the final numbers | Every number in this README can be traced to the exact code and cases that produced it, and reproduced |
| Claude Haiku 5.5 for the LLM baseline, kept through the RAG stages | Claude Opus 5.5 or Sonnet 5.5; a free hosted open-weight model | Cents per run, so configurations can be compared freely on the dev set. The same model through stages 4 to 9 means a gain comes from retrieval, not from a model change. A stronger model would likely start higher, so the RAG gain measured here may be larger than it would be with Opus. A free trial endpoint was ruled out as the main model: it can change or disappear mid-project and reports no cost; an open-weight model joins the stage 10 comparison instead |
| The LLM baseline always gives its best chapter 85 code and abstains only when the product is out of scope | Also abstain when unsure | The baseline measures what the model knows on its own, with its best chance. Abstaining for lack of evidence belongs to RAG, where there is evidence to weigh |
| Native structured output (`with_structured_output(method="json_schema")`) | Tool calling (LangChain's default); free text and a regex | The API guarantees JSON in the schema even with the model's thinking on. With thinking on, a tool call cannot be forced, and a missing call would count as an abstention: noise in the baseline instead of knowledge |
| A code counts only if it exists in the HTS: the union of the 2025 and 2026 basic editions and the current release | Accept any well-formed code; check only the current release | An invented code must never reach a user. The cases date from 2025 on, so a code may have changed since. An invented statistical suffix on a real 8-digit line keeps the 8 digits: scoring stops at 8 |
| The product description goes in a delimited data block, with angle brackets escaped | Description inside the instructions | Text from outside the system is data, never instructions (prompt injection); escaping stops a description from closing the block |
| Cost computed in code from token counts and a dated price table | Langfuse's cost; no cost | Every answer carries its cost even with tracing off, and the price used is recorded in `run.json` |
| A billed call never raises: refusals, unreadable answers and invented codes become abstentions with their cost | Raise and let the run record an error | A raised error loses the cost and would be retried at a new cost. Errors before the provider answers (network, authentication) still raise, and `--resume` retries them |
| Langfuse Cloud, optional | Self-hosted Langfuse; no tracing | Self-hosting needs ClickHouse, Redis and object storage, too heavy for a laptop. Only public CBP descriptions, answers, token counts and, since stage 6, the retrieved chunks (redacted ruling excerpts and HTS lines) are sent. Tracing off changes nothing in the results, so it is not part of the configuration |
| One run per configuration; no temperature 0 | Temperature 0; repeat every case | Claude Haiku 5.5 rejects any temperature other than the default, so answers are not exactly repeatable. If a comparison is close, the cases are repeated to measure the variation |
| Supabase (free plan) through the session pooler | Postgres + pgvector in WSL2; Neon | Nothing to install on an 8 GB laptop, and the same database serves the API and the demo later. The free direct connection is IPv6 only, so the IPv4 session pooler is used. Tests never touch it |
| The index holds rulings and the current HTS chapter 85 lines | Rulings only | The LLM-only baseline mostly failed by inventing codes. An HTS line gives the current code and its official wording, and helps cases with no similar ruling in the index. Each document is marked `ruling` or `hts`. Stage 6 measured it on the dev set: searching both raises hit@8 by 10 to 18 points over rulings alone |
| Own schema with psycopg (`rag.collections`, `rag.documents`, `rag.chunks`) | `langchain-postgres` (`PGVectorStore`) | Typed columns for source, section, ruling and codes; plain parameterized SQL that stage 7 extends with full-text search. LangChain stays at its interfaces: `Embeddings` here, `BaseRetriever` in stage 6 |
| A collection is one chunking strategy with one embedding model | One table per experiment; overwrite the index each time | Stage 6 compares 2 × 2 collections side by side in the same database, and the collection name and hash enter the run configuration |
| Rulings split by section (description, analysis, holding), each chunk starting with a context line (ruling, date, subject, section) | Fixed-size chunks; whole rulings | NY rulings follow a fixed template. A loose analysis sentence does not say which product it is about; the context line does. Header, address, greeting, boilerplate and signature are left out |
| Personal data in three layers: requester names replaced by `[requester]`, independent detectors (honorific + name, email, phone, address), and the author's review of a dry run | Redaction only; reviewing 260 rulings by hand | Rulings are public, but this project should not republish names. Redaction misses names in the body; a ruling with any detector hit is left out whole (4 of 260, all a brand starting with "Dr."). Losing a few rulings is better than publishing a name |
| `nvidia/nemotron-3.5-embed-1b` (2,048 dimensions) through NVIDIA's free trial endpoint | OpenAI `text-embedding-3-small`; Voyage; the 8B version (4,096 dimensions) | Free, and the weights are open: if the trial endpoint changes, the same model can run elsewhere and the vectors stay valid. The trial does change: the first choice, `nemotron-3-embed-1b`, had been retired from it (HTTP 410) by the time of the first build. The LLM was not given a free trial endpoint (stage 4) because it has no such way out. Stage 6 adds a second model for comparison |
| Exact vector search, no HNSW index | An approximate (HNSW) index | About 2,000 chunks per collection scan in milliseconds. An approximate index would mix index recall into the stage 6 comparison of models. pgvector cannot index a `vector` column above 2,000 dimensions anyway; at scale the path is `halfvec` (indexable up to 4,000) or fewer dimensions |
| A collection is rebuilt in one transaction that ends by checking the exclusions | Insert in place; check before writing | Readers see the old version until the commit; a failure or a dropped connection leaves it untouched; an excluded ruling that reached the index rolls everything back (rule 5) |
| Index tables in their own `rag` schema, with every grant to `anon` and `authenticated` revoked | The `public` schema | Supabase's Data API exposes `public` with the project's public key. Writable chunks would let anyone plant a prompt injection; the Data API is also turned off |
| Integration tests read `TEST_DATABASE_URL` and refuse Supabase hosts | Reuse `DATABASE_URL` | Integration tests drop and rebuild data; running the suite with `.env` pointing at the real index must never write there |
| Rulings whose chapter 85 code left the HTS are kept and flagged (19 of 260) | Drop them | Their description and analysis are still good precedents. The document is marked and each chunk says "code no longer in the current HTS". Dropping them has not been measured yet |
| voyage-4-large as the second embedding model, at 2,048 dimensions | OpenAI `text-embedding-3-large`; the Nemotron 8B model | Anthropic has no embedding model and recommends Voyage AI. Same dimensions as Nemotron, so both share one schema and the comparison is about the models. Reached through MongoDB Atlas; the first 200M tokens are free, but without a payment method the account is limited to 3 requests and 10K tokens per minute, too slow to build an index |
| Fixed windows of 400 tokens with 80 of overlap as the second chunking | Semantic chunking; smaller windows | The usual RAG baseline, against the structure-aware split. Windows end at sentence boundaries and start with a context line (ruling, date, subject). On the dev set the split by section won with both models |
| Configurations chosen by the search alone; only finalists get an LLM run | Run the LLM on every configuration | Measuring the search is free and repeatable; LLM runs cost money and vary between runs. The rule (hit@8, then MRR@10, then hit@1; a runner-up only within 1 case) was fixed before measuring, so the dev results could not bend it |
| 8 chunks in the prompt (hit@8 as the selection metric) | 5 or 10 chunks | hit@8 equals hit@10 in seven of the eight configurations on dev, so more chunks add tokens without evidence; hit@8 is the share of cases where the right code is at least in front of the model |
| Citation scored from the manifest's codes: supported answers and citation precision | An LLM judge; Ragas faithfulness | A ruling's code is known, so whether a citation supports an answer is an exact check, free and repeatable. Citations are first filtered to rulings actually retrieved for the question |
| A separate prompt for RAG; the baseline prompt is untouched | One prompt for both | The baseline's runs stay valid, since its prompt hash does not change. The RAG prompt adds the evidence block and the citation rules; retrieved text is escaped and kept out of the instructions |
| Search on a read-only connection | The ingestion connection | Retrieved text and user text never travel on a connection that can write. Since stage 8 the API also logs in as its own read-only role (below) |
| The collection's build time is part of the run configuration | Its input hash only | A rebuild with the same inputs still makes new vectors, so resuming a run across a rebuild is refused |
| Query embeddings priced at the list price | Count them as free (they are, within the free tier) | Cost per question should hold after the free tier ends; Voyage adds about $0.00002 per question |
| Full-text search from a generated `tsvector` column with a GIN index | A separate text index table; a search engine (Elasticsearch, OpenSearch) | Postgres fills the column for existing and future chunks, so no build changes and nothing is re-embedded. Same database, same transaction, same read-only connection |
| Full-text query words joined by OR, ranked by `ts_rank_cd` | `plainto_tsquery` as is (AND); `websearch_to_tsquery` | A description has 10 to 40 words and almost no chunk holds them all, so AND returns nothing. The question is only a query parameter: `plainto_tsquery` ignores any query syntax typed by the user, and its output is turned into OR inside SQL |
| Reciprocal rank fusion, k = 60, 50 candidates per search | A weighted sum of normalised scores | RRF uses positions only, so cosine distances and `ts_rank_cd` values never need a common scale, and it has no weight to tune on 50 cases. k = 60 comes from the original paper (Cormack, Clarke and Büttcher, 2009) |
| Rerankers through LangChain's `BaseDocumentCompressor`, 30 candidates, two providers | A local cross-encoder; one reranker | A local model does not fit an 8 GB laptop. Two providers show whether "reranking" helps at all or only one model does: on dev, Voyage's helped and NVIDIA's hurt. Outputs are mapped back by chunk id, so a reranker that drops metadata fails loudly |
| NVIDIA `nemotron-3.5-rerank-1b` and Voyage `rerank-3` | `llama-nemotron-rerank-1b-v2`; `rerank-2.5` | The planned NVIDIA model had been retired from the trial (HTTP 410), like every reranker the installed LangChain package knows; its successor is registered with the package by endpoint. Voyage's `rerank-3` replaced `rerank-2.5` at the same price. The trial's model turnover (an embedding model was retired in stage 5 too) is why each model is now checked live before it is planned on |
| Stage 7: a single finalist, strictly above the vector search; adopt only on McNemar p < 0.05 at 6 digits | Two finalists; adopt the numerically better one | One LLM comparison needs no correction for multiple tests, which keeps the smallest detectable gain at 6 cases. A variant that does not prove better stays out: it costs more and adds an external call |
| Search variants are compared case by case (sign test on rank moves, McNemar on hit@8 and hit@1) | Compare the overall hit rates | The same 50 cases are searched by both variants, so pairing them separates "the reranker reordered" from noise. It showed that the NVIDIA reranker made the order worse (p ≈ 0.035) while its hit@8 differed by 2 cases only |
| The test set was not run in stage 7 | Run it to fill the results table | Nothing beat vector RAG on dev, so no new configuration was chosen; the test set only reports chosen configurations (rule 9) |
| One composition root (`assembly`) builds the classifier for the evaluation and the API | Each entry point wires its own | The API must serve exactly what was measured. One function builds the search, model, prompt and HTS table, and the run configuration it returns is the one stored with each run |
| Synchronous endpoints with a pool of 1 to 4 connections | `async` endpoints with an async driver | psycopg, LangChain's retriever and the provider clients used here are synchronous; FastAPI runs sync endpoints in a thread pool. Four connections fit the free Supabase pooler |
| A read-only database role (`classifier_reader`), checked at startup | Connect with the owner's URL | The role has `SELECT` on `rag` only, read-only transactions and a 5 s statement timeout. The API refuses to start if its connection could write, so a wrong URL fails loudly instead of quietly running with write access |
| Rate limits in memory: 10 questions per minute per client, 200 per day in total | `slowapi`; a Redis counter | One process, run locally: about 40 lines tested with a fake clock, no new dependency. The daily cap bounds what a forgotten open port can cost |
| The duty rate comes from the local HTS file | Ask the model; leave it out | The rate is data, not reasoning: the code's own `general` column, or its nearest ancestor's. The model only picks the code, which is validated against the HTS |
| The stage-8 run goes through the HTTP layer, in process (`rag-api`) | Call the classifier directly; a separate `uvicorn` | It exercises validation, serialization, errors and the pool, so the numbers describe the service. In process, the run's configuration is known without a config endpoint and no server has to be started first |
| Retrieval gate in CI: fail if hit@8 on dev drops more than 1 case below the published result | Recompute the baseline; rerun the LLM on every PR | Search alone is cheap (55 query embeddings) and deterministic enough; 1 case absorbs the query-embedding noise seen in stage 7. It refuses to run if the index was rebuilt since the baseline |
| `ingestion fetch-rulings` downloads exactly the rulings listed in the index manifest | Share the raw rulings; repeat the browser-seeded collection | Raw rulings name requesters, so they stay out of git; the collection started from searches saved in a browser, which a clone cannot repeat. Fetching numbers already published in a manifest is not enumeration (rule 8) |
| Provider timeouts and retries are part of the run configuration | Library defaults | Anthropic: 30 s, 2 retries; Voyage query embeddings: 30 s (the library default is 600 s). A timeout changes which questions get an answer, so changing it makes a new run, not the same one |
| The agent is LangChain's `create_agent` with the answer through `ProviderStrategy` | A hand-written tool loop; LangGraph from scratch; structured output as a tool | `create_agent` is the library's supported agent API: the loop, parallel tool calls and the call-limit middleware come tested. `ProviderStrategy` uses the API's native structured output, the same mechanism as the chain, so both answer in one schema. Checked live on Haiku 5.5 before planning |
| Three read-only tools: search, HTS lookup, read a ruling | More tools (duty rates, notes, web); a single search tool | They match the chain's error analysis: a second search for the 4 misses, reading the code's lines for the near misses, a whole ruling when a passage is not enough. None can write, so a prompt injection has nothing to change (security table, stages 6 to 9) |
| A hard limit of 8 model calls and a soft budget of 10 tool calls | One limit only; no limits | Model calls are what costs money and time, so they stop the loop. A tool budget that refuses with a message lets the model still answer with what it has, instead of losing the question |
| `get_ruling` serves only rulings a search in an earlier turn returned | Any ruling number | The model could ask for ruling numbers it remembers from training. Serving only what a search found keeps every piece of evidence traceable to a search, and makes "rulings grounded" a real check. Excluded rulings are not in the index, so they cannot be served either way |
| Process adherence (three rules from the steps) instead of tool-choice accuracy | Label the right tool per question | Labels would encode one "correct" path and reward imitating it. The rules check behaviour that any good path has, and need no extra labelling |
| Adopt the agent only on McNemar p < 0.05 at 6 digits and more cases gained than lost; at most 3 dev runs | Adopt it if its accuracy is higher; tune until it wins | Fixed before the first run, like stage 7's rule. The run cap and the list of what may change between runs keep the dev set from being fitted by repeated tries |
| A new abstain reason, `step_limit` | Count it as `unparsable` | It is a different failure (the agent ran out of calls, not out of format), and the report should show how often it happens |
| Cost from a callback ledger of every model call | Add up the messages in the final state | `create_agent` raises on an answer that does not parse, and the messages are lost with the exception. The ledger sees every call as it ends, so a billed question always carries its cost |
| Parallel tool calls allowed, each counted against the budget | Force one tool per turn | It is the model's default behaviour, and turning it off would change cost and latency. The per-question state is locked (LangChain may run parallel calls on threads), steps keep the order they were asked in, and a `get_ruling` in the same turn as the search that finds its ruling is refused |
| Stage 9 stopped after 2 of the 3 allowed dev runs; the agent is not adopted and the test set was not run | Use the third run on another prompt change | Run 2 was 4 gained against 2 lost; the bar needs about 7 against 1. A third try would tune the prompt to the dev cases, which is what the run cap exists to prevent |
| A tool's database or retriever error raises, even after paid calls | Turn it into an abstention | It is infrastructure, not the model's answer: the run records the error class and `--resume` retries the question, so an outage never counts as a wrong answer |
| A model catalog (`rag/models.py`) and `run --model`, for `rag-vector` only | A new classifier per model; models for every classifier | One pipeline with the model as the only change isolates the model's effect. The agent and the API stay on the chosen model; extending them is a catalog entry when a model earns it |
| Own NVIDIA adapter: bind the JSON schema as `response_format`, parse the reply ourselves | LangChain's `with_structured_output` | The NVIDIA integration does not support `include_raw`, which every classifier needs to keep the cost of an answer that does not parse. Binding the schema and parsing in one small function keeps the same contract: a bad reply becomes `unparsable` with its cost |
| One stop-reason reader for both formats (`refusal`, `max_tokens`, `finish_reason: length`) | One reader per provider | Anthropic and OpenAI-style APIs name the same events differently; one function maps both, so a cut or refused answer is the same abstention whichever model gave it |
| Input and output tokens recorded per question | Cost only | With free models the cost is $0 and says nothing; tokens show how much each model reads and writes. They compare runs of one model, not models with each other (different tokenizers) |
| The default model's run configuration unchanged; `provider` and `price_note` only for other models | Add the new keys to every run | A Haiku run keeps the same configuration, and so the same configuration hash, as before stage 10, so its identity stays comparable with earlier runs |
| Generous limits for free models: 16,384 output tokens, 300 s, no retries | Haiku's limits; calibrate with a paid-for run | They are reasoning models (about 1,200 to 1,700 output tokens in the probe); tight limits would turn thinking into abstentions. No retries, so the run shows how often the trial endpoint fails |
| One dev run per model, the stage-6 rule (McNemar p < 0.05 and more gained than lost) | Several runs and the best one | The question is whether the system depends on its model, not how far a model can be tuned; one run per model keeps the dev set from being fitted |
| OpenAI left out, with the place it would plug in documented | Open an account for the comparison | No key, and the NVIDIA API already uses OpenAI's format: adding OpenAI is a catalog entry, a provider with its key check and a `ChatOpenAI` builder |
| Official MCP Python SDK 2.x (`MCPServer`) | FastMCP 2 as a separate package; LangChain's MCP adapters | It is the reference implementation of the protocol and ships an in-memory client for tests. LangChain's adapters connect an agent to MCP servers as a client; they do not build a server |
| stdio transport, local only | Streamable HTTP | The client starts the server itself, so there is no port, login or public endpoint to secure. Publishing is a stage 12 decision |
| `classify` exposed beside the three research tools | Only the agent's three tools; only `classify` | `classify` returns the answer that was measured (78% at 6 digits on test). The research tools let any client's model work with the same index, which is the reason to offer MCP at all |
| `get_ruling` serves any indexed ruling, with no "search first" gate | Keep the agent's gate | The gate keeps the agent's citations grounded within one question; an MCP session has no question boundary. Every indexed ruling is public and redacted, and the evaluation rulings are never indexed |
| Every tool catches its own errors and returns a generic message | Let the SDK report exceptions | The SDK would log the full traceback, which can contain the database URL or a key (rule 7). The client gets "unavailable" or an internal error with a request id; the log gets the exception class |
| The tool logic shared with the agent as stateless functions | A second copy for MCP | The agent and the MCP tools return the same text, so the agent's runs stay comparable and a fix lands in both |
| Traces record a failed step with its exception class, not its message (`RedactingCallbackHandler`) | Langfuse's handler as is | Langfuse stores `str(error)` as the status of a failed step, and a provider or database message can hold a key or part of the database URL (rule 7). The class says what failed; the detail stays out of an external service |
| A static demo page built from recorded answers | A hosted API or chat app; a notebook | A hosted service needs keys, a database and a budget open to the internet. The page needs none, and the recorder runs the real service once (`demo record`) |
| GitHub Pages, built by CI from the committed answers | Commit the built HTML; another host | The page is rebuilt from `demo/answers.json` on every push to main, so it can't drift from the code that renders it, and the build has no secret |
| No JavaScript; every recorded text escaped; a CSP that allows no script | Render passages as Markdown or HTML | Ruling text and model output are data, not markup. Links go only to CBP pages rebuilt from a validated ruling number |
| The examples are test cases the system answered correctly, labelled as selected and shown next to CBP's answer | Invented products; random test cases | A demo shows what the system does; the accuracy comes from the results table. Showing CBP's code makes each example checkable |
| A GIF made from page screenshots instead of a narrated video | A screen-recorded video | It is reproducible from a script, plays on the README, and weighs under 1 MB |
