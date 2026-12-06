# CLAUDE.md

Context for AI coding assistants working in this repository.

## Project

Customs classification assistant: given a product description, it suggests the US tariff code (HTS) and cites the CBP customs rulings that support it. Built with RAG on Postgres + pgvector and LangChain, with evaluation and observability (Langfuse) as first-class parts of the system.

- **Purpose:** portfolio and learning project. The learning goals are RAG and how to choose a RAG configuration with measurements, LangChain, observability, and software engineering principles. Explain decisions and trade-offs; the author needs to defend each one in technical interviews.
- **Scope of v1:** one HTS chapter (likely 85), 50–100 rulings. Headline metric: accuracy at 6 digits (the Harmonized System level, shared internationally), also measured at 4 and 8 digits, plus citation accuracy, abstention rate, cost and latency per question.
- **Out of scope:** legal advice, replacing a customs broker, non-tariff restrictions, country-of-origin surcharges (Section 301), full schedule coverage.

## Inviolable rules

1. **No employer data.** Never add documents, numbers, examples or the name of any company the author works or worked for. Examples stay generic.
2. **No secrets in the repository.** No API keys, tokens or passwords in code, tests, fixtures, notebooks or docs. Configuration comes from environment variables (`.env`, which is gitignored). `.env.example` holds variable names and local-only placeholder values.
3. **No personal data** in code, docs, commits or test data.
4. **English** for README, code, identifiers, comments and commit messages. The repository is public.
5. **No evaluation leakage.** Rulings in the test set never enter the search index, and neither do rulings that cite, modify or revoke them.
6. **Every LLM provider call is mocked in `tests/`.** Real-model runs belong in `evals/`.

## Commands

```bash
uv sync                          # install (Python 3.13, locked deps)
cp .env.example .env             # once per clone; Compose and Settings read it
uv run ruff check .              # lint
uv run ruff format .             # format
uv run mypy                      # strict type check (src and tests)
uv run pytest                    # unit tests only (integration deselected by default)
docker compose up -d --wait      # Postgres 17 + pgvector
uv run pytest -m integration     # integration tests; skip locally without a DB, fail in CI
```

## Architecture

Package `src/customs_classifier/`:

| Module | Responsibility | Must not |
| :---- | :---- | :---- |
| `domain/` | Domain types (`HTSCode`, rulings, results) and own `Protocol` interfaces | Import database, HTTP, LangChain or LLM code |
| `ingestion/` | Parse, chunk, embed, store; enforce the test-set exclusion | Answer questions |
| `retrieval/` | Search as LangChain `BaseRetriever` (vector → hybrid → rerank) | Generate answers |
| `rag/` | `classify_product` use case: retrieve, prompt, validate (Pydantic), cite | Depend on a concrete database |
| `agent/` | Tool-using agent (stage 9) | — |
| `api/` | FastAPI layer (stage 8) | Hold business rules |
| `config.py` | `Settings` from environment (`pydantic-settings`, keys as `SecretStr`) | — |
| `db.py` | Connection and `check_health` | — |

Model and retrieval use LangChain's interfaces (`BaseChatModel`, `BaseRetriever`) directly; own `Protocol`s exist only where LangChain has none (tariff lookup, ruling repository).

## Conventions

- Test first: write the failing test, watch it fail, then implement.
- Small commits, work on a branch, merge by pull request with CI green.
- No improvement without a number: every RAG change is measured against the baseline on the same test set and recorded in the README results table.
- Every new design choice gets a row in the README "Design decisions" table (decision, alternatives, why).
- Add a dependency only in the change that uses it.
- Design docs and plans live in `docs/superpowers/` (written in Portuguese for the author). This folder is gitignored and never published.

## Current stage

Stage 0 (foundation) is implemented; it is done once the first GitHub Actions run is green (the Compose-based integration job has not run yet). Next: stage 1, downloading chapter 85 rulings and the HTS, recording source and date for each file.
