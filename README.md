# Customs Classification Assistant

[![CI](https://github.com/almirgouvea/tariff-classification-rag/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/almirgouvea/tariff-classification-rag/actions/workflows/ci.yml)

A RAG assistant that suggests the US tariff code of an imported product and **cites the customs rulings that support it**, so an analyst can check the answer before the goods ship.

**[▶ Live demo](https://almirgouvea.github.io/tariff-classification-rag/)**: selected test cases the system answered correctly, recorded from the real system and shown next to the code US Customs gave. Every test answer, right or wrong, is in the [published predictions](evals/runs/20261215-195519-rag-vector-test/predictions.jsonl).

[![The demo page: a gallery of products with their suggested codes, then one answer with the rulings it cited](docs/demo.gif)](https://almirgouvea.github.io/tariff-classification-rag/)

**78% correct at 6 digits on a held-out test set (42% for the LLM alone), at $0.0008 and 5 seconds per question, with every cited ruling checked against what was actually retrieved.**

The aim of this project is to:

- build a retrieval-augmented generation (RAG) system end to end, from polite data collection to a served answer;
- choose every part of it by measurement: held-out evaluation sets, a guard against evaluation leakage, paired statistical tests and decision rules fixed before each run;
- start with a fixed LangChain chain and keep an agent only if it beats the chain (it did not);
- trace cost, latency and every step with Langfuse;
- defend against prompt injection: retrieved text kept apart from instructions, output validated, citations limited to retrieved rulings;
- serve it as a FastAPI service on a read-only database role and as an MCP server, and publish a static demo built in CI;
- keep the software engineering honest: strict typing, tests that mock every LLM call, CI on every pull request.

**Stack:** Python 3.13 · LangChain · Claude Haiku 5.5 · Voyage and NVIDIA embeddings · Postgres + pgvector (Supabase) · Langfuse · FastAPI · MCP · GitHub Actions and Pages.

---

## 1. Business Problem

When an imported product is declared under the wrong tariff code, customs can hold the shipment until it is reclassified. The cargo sits for days, the importer pays storage and container demurrage, and may also owe fines and the duty difference. Much of the cost comes from the delay, not the tariff itself.

Finding the right code means reading the tariff schedule and searching past customs rulings for similar products. This is slow, and getting it wrong is expensive.

The user is a trade compliance analyst who needs **a first classification and the sources to verify it** before the import declaration is filed. Given a product description, the assistant returns the most likely tariff code, the rulings on similar products that support it, when it finds any (with the relevant passage), and the duty rate from the schedule. When the evidence is weak, it says it found nothing instead of guessing.

## 2. Business Results

On the test set (50 chapter 85 products the system never saw while it was built, plus 5 out-of-scope products):

| System | Correct at 6 digits | In-scope abstention | Cost / question | Median latency |
| :---- | :----: | :----: | :----: | :----: |
| Most common code (floor) | 2% | 0% | $0 | < 1 ms |
| LLM alone, Claude Haiku 5.5 (baseline) | 42% [29.4–55.8] | 42% | $0.0004 | 4.5 s |
| **Vector RAG over rulings and the schedule (chosen)** | **78% [64.8–87.2]** | **6%** | **$0.0008** | **5.0 s** |

- Against the LLM alone, RAG got 19 cases right that the baseline missed and lost 1 (McNemar p < 0.0001).
- The LLM alone knew the products but not the current schedule: most of its abstentions were codes that do not exist. With the schedule's lines retrieved next to the rulings, in-scope abstention fell from 42% to 6%.
- 39 of its 41 citations name a ruling whose code agrees with the answer at 6 digits. 14 of its 39 correct answers cite no ruling: the prompt asks for none when no retrieved ruling supports the code.

Brackets are 95% confidence intervals. All runs, predictions and metrics are committed in [`evals/runs/`](evals/runs/); the full table, also at 4 and 8 digits, is in [docs/results.md](docs/results.md).

## 3. Business Assumptions

- **US data:** rulings from US Customs ([CBP CROSS](https://rulings.cbp.gov/)) and the US tariff schedule ([USITC HTS](https://hts.usitc.gov/)). Each ruling describes a product and states its code, so it is both search corpus and ground truth.
- **6 digits is the headline metric:** the first 6 digits of a tariff code are the Harmonized System, shared by 200+ countries (including Brazil's NCM); digits 7–10 are national. Accuracy at 4 and 8 digits is reported too.
- **One chapter:** chapter 85 (electrical machinery and electronics), New York rulings from 2025 on: 368 kept rulings, 256 of them in the search index.
- **An abstention counts as wrong** on in-scope products, so the system cannot look better by answering less. An out-of-scope product (chapters 84 and 90) is right only when no code comes out.
- **Out of scope:** replacing a licensed customs broker, legal advice, non-tariff restrictions, country-of-origin surcharges (e.g. Section 301) and the rest of the schedule.

> **Disclaimer:** this is a portfolio and learning project. Its output is not legal or customs advice.

## 4. Solution Strategy

The work ran in steps, each ending with something working and measured:

1. **Collect the data politely:** one ruling per second through the public CROSS API, the HTS from its JSON API. Raw ruling text stays out of git, because rulings name the companies that asked.
2. **Hold out the evaluation sets:** 55 dev and 55 test cases. Their rulings, near-duplicates and rulings that revoke them never enter the index.
3. **Build the evaluation harness** with two trivial floors, then the **LLM-only baseline**.
4. **Index:** split rulings by section (description, analysis, holding), redact names, embed into Postgres + pgvector. Two chunking strategies × two embedding models were compared by the search alone.
5. **Vector RAG:** 8 retrieved chunks in a delimited data block, a validated structured answer, citations kept only if retrieved. Reported once on test.
6. **Try to beat it, on dev only:** hybrid search and reranking, a tool-using agent, open-weight models.
7. **Ship it:** a FastAPI service, an MCP server and a static demo page.

```mermaid
flowchart LR
    Q["Product description"] --> RET["Vector search<br/>pgvector, 8 chunks"]
    RET --> DB[("Rulings + HTS lines<br/>Postgres")]
    RET --> LLM["Claude Haiku 5.5<br/>evidence in a data block"]
    LLM --> VAL["Validate<br/>code exists in the HTS,<br/>citations were retrieved"]
    VAL --> A["Code, cited rulings,<br/>duty rate, or abstention"]
```

Modules and their boundaries are in [docs/architecture.md](docs/architecture.md).

## 5. How It Was Evaluated

- **Dev chooses, test reports.** Every configuration was chosen and tuned on the dev set. The test set was run once, to report the chosen system against the baseline, and the code refuses to run it in CI.
- **No leakage.** The 118 rulings in [`evals/index_exclusions.csv`](evals/index_exclusions.csv) (evaluation cases, their near-duplicates, rulings that revoke or modify them) are checked inside the transaction that builds the index.
- **Paired comparisons.** With 50 cases a confidence interval is about ±14 points, so two systems are compared on the same cases with an exact McNemar test, which counts only the cases where they disagree.
- **Decision rules fixed before the run.** A change is adopted only if McNemar p < 0.05 at 6 digits and it gains more cases than it loses.
- **The search is measured alone first** (hit@k, MRR), and only finalists get a paid LLM run.
- **Every run is traceable:** committed with its code commit, the set's hash and its configuration (model, prompt hash, prices), which `--resume` checks. The model is not deterministic, so a repeat run can differ by a few cases; that is why differences are tested, not eyeballed.

Details and every metric: [docs/results.md](docs/results.md). How the sets were built: [docs/data.md](docs/data.md).

## 6. What Was Tried and Rejected

Each challenger ran on the dev set against the chosen vector RAG (82% at 6 digits on dev). None passed the decision rule, so the test set was not run for any of them.

| Challenger | Correct at 6 digits (dev) | Gained / lost | McNemar p | Cost / question | Median latency | Why it was rejected |
| :---- | :----: | :----: | :----: | :----: | :----: | :---- |
| Hybrid search + Voyage reranking | 82% | 2 / 2 | 1.0 | $0.0019 | 6.0 s | Same score at 2.7× the cost |
| Agent with 3 read-only tools | 86% | 4 / 2 | 0.69 | $0.0032 | 8.9 s | +4 points, not significant, at 4.5× the cost |
| Qwen4 35B-A3B (open weights, NVIDIA trial) | 82% | 3 / 3 | 1.0 | free* | 15.5 s | Same score at 3× the latency |
| Nemotron 3.5 Lightning 30B-A3B (open weights) | 78% | 2 / 4 | 0.69 | free* | 42.9 s | Behind, at 9× the latency |

\* Free on NVIDIA's trial; only the query embedding is paid.

Seven search variants (vector and hybrid search, each alone and with an NVIDIA or a Voyage reranker, plus full-text search alone) were measured before the hybrid finalist was chosen. The vector search already found the right code in the top 8 for 92% of dev cases, which left little for reranking to fix.

## 7. Key Design Decisions

| Decision | Alternatives considered | Why |
| :---- | :---- | :---- |
| Abstention counts as wrong, and is reported beside accuracy | Accuracy on answered cases only | Saying "not found" is a feature, but accuracy must not rise by answering less |
| A fixed chain first; an agent only if it beats the chain with numbers | Start with an agent | Classification always follows the same steps; the agent's +4 points on dev were not significant, at 4.5× the cost |
| Postgres + pgvector, exact search | Qdrant or another vector database; an HNSW index | One database for vectors, full-text search and metadata; about 2,000 chunks scan in milliseconds, and an approximate index would mix index recall into the comparison of models |
| Rulings split by section (description, analysis, holding) | Fixed 400-token windows | Measured: sections with `voyage-4-large` found the right code in the top 8 for 92% of dev cases, the best of four collections |
| Search configurations chosen by the search alone; only finalists get an LLM run | An LLM run for every configuration | Search is cheap to measure; LLM runs cost money and are noisy |
| A code counts only if it exists in the HTS | Trust the model's code | The LLM alone invented codes; an invented code becomes an abstention |
| Retrieved text in a delimited data block, citations kept only if retrieved | Rulings pasted into the instructions | The classic RAG prompt injection is a document that says "ignore your instructions" |
| A billed call never raises: refusals and unreadable answers become abstentions with their cost | Let them raise | The run stays complete and its cost stays honest |
| LangChain interfaces (`BaseChatModel`, `BaseRetriever`) for model and search; own `Protocol` only where LangChain has none | LangChain everywhere; pure ports and adapters | Decouples where it matters without re-wrapping abstractions that are already swappable |
| Claude Haiku 5.5 kept from baseline to service | Larger Claude models; free open-weight models | Cents per run, so configurations could be compared freely; the open models matched or trailed it at several times the latency |

All 122 decisions, grouped by theme: [docs/design-decisions.md](docs/design-decisions.md).

## 8. Engineering and Security

- **Read-only at query time:** the API and the MCP server connect as a role that can only `SELECT` on the index, and refuse to start if the role is a superuser or can write to the index. The agent's and the MCP server's tools are read-only.
- **Secrets never reach logs or errors:** keys are `SecretStr`, the database URL is hidden from `repr`, database errors never echo the driver's message, and tests assert that no secret appears in a full traceback.
- **Cost abuse:** a maximum description length, a cap on retrieved chunks and output tokens, and rate limits (per client address on the API, per tool on the MCP server).
- **Observability:** each question is one Langfuse trace, with the search, the model call, tokens, cost, latency and the exact prompt; in the [example trace](docs/langfuse-trace.png) the search takes 4.0 s of 8.4 s and the model call costs $0.0008.
- **Safe rendering:** the demo page has no JavaScript, escapes every recorded text and sends a Content Security Policy that allows no script.
- **Tests and CI:** unit tests mock every provider call, so they run free and offline; integration tests run against the real Docker Compose Postgres; `ruff` and strict `mypy` run on every pull request, and CI builds the demo page from the committed answers. None of this needs a key: API keys stay out of GitHub by choice. The retrieval gate (fail if search quality on dev drops) runs locally before any pull request that changes the search; it and a weekly dev run stay in the workflow for forks that add their own keys.

## 9. How to Use It

**Without any key:**

```bash
uv sync                                         # Python 3.13 and locked dependencies
uv run pytest                                   # unit tests: fake models, no database, no network
uv run python -m tariff_classifier.demo build   # render the demo page from the recorded answers
```

**With your own keys** (Anthropic, Voyage, a free Supabase project), you can rebuild the index, run the evaluations, start the API (`uv run uvicorn tariff_classifier.api.app:app`) or connect the MCP server to Claude Code or Claude Desktop. Step by step: [docs/usage.md](docs/usage.md).

## 10. Conclusion

Retrieval was the change that mattered: from 42% to 78% at 6 digits on unseen products, because it put the current schedule and real precedents in front of the model. Nothing tried after it, from reranking to an agent to other models, showed a significant improvement, and each cost more or was slower, so the decision rules set before each run kept the simpler system. With 50 cases per set, only large differences are visible; the paired tests make that limit explicit instead of hiding it.

## 11. Next Steps

- A larger evaluation set, so smaller differences (such as the agent's +4 points) can be confirmed or ruled out.
- More chapters of the schedule, and rulings from other CBP offices.
- A mapping to Brazil's NCM, which shares the first 6 digits.
- A hosted instance of the API behind authentication.

---

**Documentation:** [results and experiments](docs/results.md) · [design decisions](docs/design-decisions.md) · [data and evaluation sets](docs/data.md) · [architecture](docs/architecture.md) · [running it](docs/usage.md)

**Data sources:** [CBP CROSS](https://rulings.cbp.gov/) (customs rulings) · [USITC HTS](https://hts.usitc.gov/) (Harmonized Tariff Schedule)
