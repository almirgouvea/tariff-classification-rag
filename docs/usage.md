# Running it

Setup, the search index, the API, the MCP server and the evaluations in CI. [Back to the README](../README.md).

## Setup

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
uv run python -m tariff_classifier.evaluation run --classifier rag-vector --collection sections__voyage-4-large --search hybrid --rerank voyage  # a hybrid search variant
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

Example with an invented product (not from the evaluation sets), recorded when the API was built:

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

[`.github/workflows/evals.yml`](../.github/workflows/evals.yml) holds two jobs that need keys and the hosted index:

- **Retrieval gate**, on pull requests that touch the search code or the dev set: `evaluation retrieval-gate` searches the 55 dev cases and fails if hit@8 falls more than 1 case below the published 46/50. It costs a fraction of a cent (55 query embeddings) and writes its result to the job summary.
- **Weekly dev run**: downloads the HTS, runs `rag-vector` on dev, compares it with the published vector RAG dev run (McNemar) in the job summary and uploads the run folder as an artifact. It never commits and never fails on accuracy; it is a report (about $0.04).

The test set never runs in CI: `evaluation run --set test` refuses when `GITHUB_ACTIONS=true` (rule 9).

API keys stay out of this repository's GitHub settings by choice, so here both jobs print a warning and skip their paid steps, and the weekly schedule is commented out. Instead, the retrieval gate runs locally before any pull request that changes the search code, the embeddings or the dev set. It reads `DATABASE_URL` and `VOYAGE_API_KEY` from `.env`, searches on a read-only session and costs a fraction of a cent:

```bash
uv run python -m tariff_classifier.evaluation retrieval-gate --collection sections__voyage-4-large
```

To run both jobs on a fork, add the repository secrets `READER_DATABASE_URL` (the read-only role, never the owner's URL), `VOYAGE_API_KEY`, `ANTHROPIC_API_KEY` and optionally `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL`, then uncomment the schedule. GitHub disables scheduled workflows after 60 days without repository activity.

## Use it from an MCP client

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

Checked with a real client when the MCP server was built: Claude Code in non-interactive mode, run with a temporary MCP configuration that held no keys and with Claude Haiku as the client's model. The tool calls and results, shortened:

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
