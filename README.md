# Customs Classification Assistant

[![CI](https://github.com/almirgouvea/tariff-classification-rag/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/almirgouvea/tariff-classification-rag/actions/workflows/ci.yml)

A RAG assistant that suggests the tariff classification of an imported product and **cites the customs rulings that support it**, so an analyst can check the answer before the goods ship.

> **Status:** stage 0 of 12 (foundation). No retrieval or LLM code yet. See the [roadmap](#roadmap).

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
| [USITC HTS](https://hts.usitc.gov/) | US Harmonized Tariff Schedule, in structured form | Duty-rate lookup |

**Why US data, and why 6 digits matter:** the first 6 digits of a tariff code are the **Harmonized System**, shared by 200+ countries (including Brazil's NCM). Digits 7–10 are national. The headline metric is therefore 6-digit accuracy, which transfers beyond the US.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline (stages 1, 2 and 5)"]
        RAW["data/raw<br/>CROSS rulings + HTS"] --> ING["ingestion<br/>parse → chunk → embed"]
        TEST["evals/test_cases.jsonl"] -. "excluded IDs" .-> ING
    end

    ING --> DB[("Postgres + pgvector<br/>chunks, embeddings,<br/>full-text index")]

    subgraph Online["Online (stages 4, 6 to 8)"]
        API["api<br/>FastAPI"] --> UC["rag<br/>classify_product use case"]
        UC --> RET["retrieval<br/>hybrid search + rerank<br/>(BaseRetriever)"]
        UC --> LLM["LLM<br/>(BaseChatModel: Claude / OpenAI)"]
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
| `ingestion` | Parse, chunk, embed and store documents. **Refuses any ruling in the test set** | Answer questions |
| `retrieval` | Search (vector, then hybrid + reranking) as a LangChain `BaseRetriever` | Generate answers |
| `rag` | The use case: retrieve → prompt → LLM → validate output → attach citations and disclaimer | Know which database is behind retrieval |
| `agent` (stage 9) | Tool-using agent | — |
| `api` (stage 8) | HTTP, input validation, error responses | Hold business rules |
| `evals/` | Run the real model against ground truth and compute metrics | Run on every pull request |

**Chain first, agent later:** classification always follows the same steps (search, decide, cite), so it is a fixed chain. An agent is added in stage 9 and kept only if it measurably beats the chain.

**Leakage guard:** test rulings never enter the search index, and neither do rulings that cite, modify or revoke them, since those repeat the correct answer.

## Quickstart

Requirements: [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv sync                          # installs Python 3.13 and locked dependencies
cp .env.example .env             # local settings; never commit .env
docker compose up -d --wait      # Postgres 17 + pgvector
uv run pytest                    # unit tests (no database, no LLM)
uv run pytest -m integration     # integration tests against the database
```

Code quality: `uv run ruff check .`, `uv run ruff format .`, `uv run mypy`. CI runs all of them on every pull request.

## Roadmap

Each stage ends with something working. No improvement is accepted without a number in the results table.

| # | Stage | Measures |
| :---- | :---- | :---- |
| 0 | Product definition, architecture, repository skeleton and CI | — |
| 1 | Download chapter rulings and the HTS, recording source and date of each file | — |
| 2 | Hold out the test set (~20 rulings: description → correct code) | — |
| 3 | Evaluation script | Accuracy at 4, 6 and 8 digits |
| 4 | **Baseline:** LLM only, no retrieval, via LangChain, traced in Langfuse | Baseline, cost, latency |
| 5 | Ingestion pipeline: extract, split by document structure, embed | — |
| 6 | Vector RAG, comparing 2 embedding models and 2 chunking strategies | Retrieval hit@5, accuracy, cost, citation quality |
| 7 | Hybrid search and reranking | With vs. without reranking |
| 8 | FastAPI service, failure handling, evals in GitHub Actions | Cost and latency per question |
| 9 | LangChain agent with 3 tools | Does the agent beat the chain? Tool choice accuracy |
| 10 | Second model provider | Claude vs. OpenAI: accuracy, cost, latency |
| 11 | MCP server exposing the tools | Works in an MCP client |
| 12 | Demo, write-up and video | — |

## Results

Filled in as each stage is measured.

| Version | Acc. 4-digit | Acc. 6-digit | Acc. 8-digit | Correct citation | Abstention rate | Cost / question | Latency / question |
| :---- | :----: | :----: | :----: | :----: | :----: | :----: | :----: |
| LLM only (baseline) | | | | — | | | |
| Vector RAG | | | | | | | |
| Hybrid + rerank | | | | | | | |
| Agent with tools | | | | | | | |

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
