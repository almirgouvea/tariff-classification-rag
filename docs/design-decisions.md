# Design decisions

Every design choice, the alternatives considered and why, grouped by theme (122 decisions). [Back to the README](../README.md).

## Product and scope

| Decision | Alternatives considered | Why |
| :---- | :---- | :---- |
| US data in v1; headline metric at 6 digits | Brazil (NCM) from the start; US with NCM mapping | Structured English data with ready-made ground truth. 6 digits is the Harmonized System, shared by 200+ countries, so results transfer to the NCM |
| Classification is the core task; duty rate is a complement; restrictions are out | Answer rates and restrictions too | The product promises exactly what the evaluation measures |
| Abstention measured alongside accuracy | Accuracy only | Saying "not found" is a feature. Without coverage, accuracy can be inflated by answering less |

## Data collection

| Decision | Alternatives considered | Why |
| :---- | :---- | :---- |
| Rulings discovered from browser-saved seeds plus citations | Enumerating ruling numbers; bypassing reCAPTCHA | Respects CBP's access control and needs far fewer requests. Citations group similar products, which is the situation RAG faces in real use |
| Raw ruling text out of git; manifest with hashes in git | Version the texts | Rulings contain requesters' names and addresses. The manifest keeps the run reproducible without publishing personal data |
| Rulings from 2025 on, each checked against the schedule of its own year | From 2022; all dates | The schedule changes even within a year (8 codes removed and 17 added in chapter 85 during 2026 alone). A short, checkable period gives trustworthy ground truth, and checking against the ruling's year separates nomenclature changes from extraction errors |
| New York (NY) rulings only | Include Headquarters (HQ) | NY rulings decide one product directly. HQ rulings handle appeals and revocations, with long and less direct texts |
| Tariff codes from the API field, the `TARIFF NO.` line and the holding sentence | API field only | The field is empty in many recent rulings; reading the text recovers them. Combining sources found 2 chapter 85 rulings the field and the header line both missed |
| HTS JSON API and yearly basic editions | The PDF schedule | Structured (code, indent, rates) and identifies its revision; parsing a PDF is fragile |
| httpx | requests, urllib | Typed, explicit timeouts, and `MockTransport` to test without the network |
| 1 request per second, exponential backoff, generic User-Agent | No limit | It is a public server; being polite is a requirement. The User-Agent identifies the project without personal data |

## Evaluation sets and leakage

| Decision | Alternatives considered | Why |
| :---- | :---- | :---- |
| Separate dev (55) and test (55) sets | One test set | Choosing chunking, embeddings and prompts on the cases that report the result would overfit them. The test set only reports a configuration already chosen |
| The question is CBP's own product description, anonymized | Questions written by hand; the ruling's subject line | Real, detailed descriptions written before the answer. Cutting at the first sign of reasoning keeps the answer out |
| Near-duplicates of a case are excluded from the index (Jaccard ≥ 0.7 over 8-word sequences) | Exclude only the case itself | CBP issues nearly identical rulings for product variants; a twin left in the index hands retrieval the answer |
| Cited precedents stay in the index; revoking and modifying rulings are excluded | Exclude every ruling linked to a case | A precedent on a similar product is the evidence RAG should find in real use. A revocation or modification restates the answer for the same product |
| Out-of-scope cases from chapters 84 and 90 | Unrelated products; no negative cases | Machinery and instruments are easily mistaken for chapter 85 products, so abstention is tested where it is hard |
| Seeded stratified selection, then a recorded human review | Random sample; hand-picked cases | Reproducible and proportional to the corpus. The review catches what the rules miss, and `review.csv` keeps each decision and replacement |
| Rulings with several product codes, or codes missing from today's schedule, are not cases | Keep them | One case, one expected code. A code the schedule no longer has could not pass the check that accepts only existing codes |
| At most 3 cases per requester; one requester's cases stay in one set | Pure proportional sampling | One requester filed 57 of the 247 usable rulings, so without a cap the sets would measure one company's product line. Keeping a requester in one set stops its near-identical products from linking dev to test. Requesters are linked by company-name words only, since shared first names would chain unrelated companies |
| Name words used by 3 or more other requesters are kept, not redacted | Redact every word of the requester's name | Company names reuse product words (audio, cable, power); redacting them would damage the description |

## Evaluation method

| Decision | Alternatives considered | Why |
| :---- | :---- | :---- |
| Own evaluation harness in the repository | Langfuse experiments; Ragas, DeepEval or promptfoo | The metric is an exact match of hierarchical codes, which no framework does better. Kept deterministic, offline and unit-tested, so every number in this table comes from files in the repository |
| An abstention counts as wrong in the headline accuracy | Accuracy on answered cases only; one weighted score | Answering less cannot raise the number. Abstention rate and accuracy on answered cases are shown beside it; a weighted score would need an invented weight |
| A code shorter than the level counts as wrong at that level | Count it as a partial abstention | An answer of 6 digits does not tell an importer the 8-digit tariff line, so it did not answer at 8 digits |
| Wilson 95% intervals on every proportion | Bootstrap; no interval | With 50 cases, differences of a few points are noise, and the interval says so. Wilson is exact to compute, needs no random sampling and behaves well near 0% and 100% |
| Exact McNemar test to compare two runs | Compare two accuracies and their intervals | Both runs answer the same cases, so only the disagreements carry information; the paired test detects much smaller differences |
| Two trivial floors (always abstain, most common code) | No floor | They show what a number means: a system must beat 2% at 4 digits to know anything about chapter 85 |
| Runs committed with the code commit and the set's hash; the test set needs committed code | Keep only the final numbers | Every number in this README can be traced to the exact code and cases that produced it, and reproduced |
| One run per configuration; no temperature 0 | Temperature 0; repeat every case | Claude Haiku 5.5 rejects any temperature other than the default, so answers are not exactly repeatable. If a comparison is close, the cases are repeated to measure the variation |
| Citation scored from the manifest's codes: supported answers and citation precision | An LLM judge; Ragas faithfulness | A ruling's code is known, so whether a citation supports an answer is an exact check, free and repeatable. Citations are first filtered to rulings actually retrieved for the question |
| The collection's build time is part of the run configuration | Its input hash only | A rebuild with the same inputs still makes new vectors, so resuming a run across a rebuild is refused |
| Query embeddings priced at the list price | Count them as free (they are, within the free tier) | Cost per question should hold after the free tier ends; Voyage adds about $0.00002 per question |
| Provider timeouts and retries are part of the run configuration | Library defaults | Anthropic: 30 s, 2 retries; Voyage query embeddings: 30 s (the library default is 600 s). A timeout changes which questions get an answer, so changing it makes a new run, not the same one |
| Input and output tokens recorded per question | Cost only | With free models the cost is $0 and says nothing; tokens show how much each model reads and writes. They compare runs of one model, not models with each other (different tokenizers) |

## Index and retrieval

| Decision | Alternatives considered | Why |
| :---- | :---- | :---- |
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
| Search on a read-only connection | The ingestion connection | Retrieved text and user text never travel on a connection that can write. Since stage 8 the API also logs in as its own read-only role (below) |
| Full-text search from a generated `tsvector` column with a GIN index | A separate text index table; a search engine (Elasticsearch, OpenSearch) | Postgres fills the column for existing and future chunks, so no build changes and nothing is re-embedded. Same database, same transaction, same read-only connection |
| Full-text query words joined by OR, ranked by `ts_rank_cd` | `plainto_tsquery` as is (AND); `websearch_to_tsquery` | A description has 10 to 40 words and almost no chunk holds them all, so AND returns nothing. The question is only a query parameter: `plainto_tsquery` ignores any query syntax typed by the user, and its output is turned into OR inside SQL |
| Reciprocal rank fusion, k = 60, 50 candidates per search | A weighted sum of normalised scores | RRF uses positions only, so cosine distances and `ts_rank_cd` values never need a common scale, and it has no weight to tune on 50 cases. k = 60 comes from the original paper (Cormack, Clarke and Büttcher, 2009) |
| Rerankers through LangChain's `BaseDocumentCompressor`, 30 candidates, two providers | A local cross-encoder; one reranker | A local model does not fit an 8 GB laptop. Two providers show whether "reranking" helps at all or only one model does: on dev, Voyage's helped and NVIDIA's hurt. Outputs are mapped back by chunk id, so a reranker that drops metadata fails loudly |
| NVIDIA `nemotron-3.5-rerank-1b` and Voyage `rerank-3` | `llama-nemotron-rerank-1b-v2`; `rerank-2.5` | The planned NVIDIA model had been retired from the trial (HTTP 410), like every reranker the installed LangChain package knows; its successor is registered with the package by endpoint. Voyage's `rerank-3` replaced `rerank-2.5` at the same price. The trial's model turnover (an embedding model was retired in stage 5 too) is why each model is now checked live before it is planned on |
| Stage 7: a single finalist, strictly above the vector search; adopt only on McNemar p < 0.05 at 6 digits | Two finalists; adopt the numerically better one | One LLM comparison needs no correction for multiple tests, which keeps the smallest detectable gain at 6 cases. A variant that does not prove better stays out: it costs more and adds an external call |
| Search variants are compared case by case (sign test on rank moves, McNemar on hit@8 and hit@1) | Compare the overall hit rates | The same 50 cases are searched by both variants, so pairing them separates "the reranker reordered" from noise. It showed that the NVIDIA reranker made the order worse (p ≈ 0.035) while its hit@8 differed by 2 cases only |
| The test set was not run in stage 7 | Run it to fill the results table | Nothing beat vector RAG on dev, so no new configuration was chosen; the test set only reports chosen configurations (rule 9) |
| `ingestion fetch-rulings` downloads exactly the rulings listed in the index manifest | Share the raw rulings; repeat the browser-seeded collection | Raw rulings name requesters, so they stay out of git; the collection started from searches saved in a browser, which a clone cannot repeat. Fetching numbers already published in a manifest is not enumeration (rule 8) |

## Generation: model, prompt and output

| Decision | Alternatives considered | Why |
| :---- | :---- | :---- |
| Claude Haiku 5.5 for the LLM baseline, kept through the RAG stages | Claude Opus 5.5 or Sonnet 5.5; a free hosted open-weight model | Cents per run, so configurations can be compared freely on the dev set. The same model through stages 4 to 9 means a gain comes from retrieval, not from a model change. A stronger model would likely start higher, so the RAG gain measured here may be larger than it would be with Opus. A free trial endpoint was ruled out as the main model: it can change or disappear mid-project and reports no cost; an open-weight model joins the stage 10 comparison instead |
| The LLM baseline always gives its best chapter 85 code and abstains only when the product is out of scope | Also abstain when unsure | The baseline measures what the model knows on its own, with its best chance. Abstaining for lack of evidence belongs to RAG, where there is evidence to weigh |
| Native structured output (`with_structured_output(method="json_schema")`) | Tool calling (LangChain's default); free text and a regex | The API guarantees JSON in the schema even with the model's thinking on. With thinking on, a tool call cannot be forced, and a missing call would count as an abstention: noise in the baseline instead of knowledge |
| A code counts only if it exists in the HTS: the union of the 2025 and 2026 basic editions and the current release | Accept any well-formed code; check only the current release | An invented code must never reach a user. The cases date from 2025 on, so a code may have changed since. An invented statistical suffix on a real 8-digit line keeps the 8 digits: scoring stops at 8 |
| The product description goes in a delimited data block, with angle brackets escaped | Description inside the instructions | Text from outside the system is data, never instructions (prompt injection); escaping stops a description from closing the block |
| Cost computed in code from token counts and a dated price table | Langfuse's cost; no cost | Every answer carries its cost even with tracing off, and the price used is recorded in `run.json` |
| A billed call never raises: refusals, unreadable answers and invented codes become abstentions with their cost | Raise and let the run record an error | A raised error loses the cost and would be retried at a new cost. Errors before the provider answers (network, authentication) still raise, and `--resume` retries them |
| Langfuse Cloud, optional | Self-hosted Langfuse; no tracing | Self-hosting needs ClickHouse, Redis and object storage, too heavy for a laptop. Only public CBP descriptions, answers, token counts and, since stage 6, the retrieved chunks (redacted ruling excerpts and HTS lines) are sent. Tracing off changes nothing in the results, so it is not part of the configuration |
| One trace per question: each answer runs as a `classify_product` run with the search and the model call inside | Search and model call traced as separate runs | Langfuse makes one trace per root run: separately, the search became a trace of its own with no session, and a question could not be read in one place |
| Export only Langfuse's own spans (`should_export_span=is_langfuse_span`) | Langfuse's default export (any `gen_ai` span); turning off the Anthropic SDK's telemetry | The SDK's own span repeated the generation LangChain's callback records, so the call showed twice and the trace's cost doubled. Filtering where spans are exported also covers any other SDK that adds its own |
| A separate prompt for RAG; the baseline prompt is untouched | One prompt for both | The baseline's runs stay valid, since its prompt hash does not change. The RAG prompt adds the evidence block and the citation rules; retrieved text is escaped and kept out of the instructions |
| A model catalog (`rag/models.py`) and `run --model`, for `rag-vector` only | A new classifier per model; models for every classifier | One pipeline with the model as the only change isolates the model's effect. The agent and the API stay on the chosen model; extending them is a catalog entry when a model earns it |
| Own NVIDIA adapter: bind the JSON schema as `response_format`, parse the reply ourselves | LangChain's `with_structured_output` | The NVIDIA integration does not support `include_raw`, which every classifier needs to keep the cost of an answer that does not parse. Binding the schema and parsing in one small function keeps the same contract: a bad reply becomes `unparsable` with its cost |
| One stop-reason reader for both formats (`refusal`, `max_tokens`, `finish_reason: length`) | One reader per provider | Anthropic and OpenAI-style APIs name the same events differently; one function maps both, so a cut or refused answer is the same abstention whichever model gave it |
| The default model's run configuration unchanged; `provider` and `price_note` only for other models | Add the new keys to every run | A Haiku run keeps the same configuration, and so the same configuration hash, as before stage 10, so its identity stays comparable with earlier runs |
| Generous limits for free models: 16,384 output tokens, 300 s, no retries | Haiku's limits; calibrate with a paid-for run | They are reasoning models (about 1,200 to 1,700 output tokens in the probe); tight limits would turn thinking into abstentions. No retries, so the run shows how often the trial endpoint fails |
| One dev run per model, the stage-6 rule (McNemar p < 0.05 and more gained than lost) | Several runs and the best one | The question is whether the system depends on its model, not how far a model can be tuned; one run per model keeps the dev set from being fitted |
| OpenAI left out, with the place it would plug in documented | Open an account for the comparison | No key, and the NVIDIA API already uses OpenAI's format: adding OpenAI is a catalog entry, a provider with its key check and a `ChatOpenAI` builder |

## Agent

| Decision | Alternatives considered | Why |
| :---- | :---- | :---- |
| Fixed chain before agent | Start with an agent | Predictable steps do not need an agent; an agent must earn its cost with numbers |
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

## Service, MCP and security

| Decision | Alternatives considered | Why |
| :---- | :---- | :---- |
| API keys as `SecretStr` via `pydantic-settings` | Reading `os.environ` ad hoc | Validated in one place when settings load (a missing value fails immediately with a clear error); keys and the database URL stay out of `repr` and of validation errors |
| One composition root (`assembly`) builds the classifier for the evaluation and the API | Each entry point wires its own | The API must serve exactly what was measured. One function builds the search, model, prompt and HTS table, and the run configuration it returns is the one stored with each run |
| Synchronous endpoints with a pool of 1 to 4 connections | `async` endpoints with an async driver | psycopg, LangChain's retriever and the provider clients used here are synchronous; FastAPI runs sync endpoints in a thread pool. Four connections fit the free Supabase pooler |
| A read-only database role (`classifier_reader`), checked at startup | Connect with the owner's URL | The role has `SELECT` on `rag` only, read-only transactions and a 5 s statement timeout. The API refuses to start if its connection could write, so a wrong URL fails loudly instead of quietly running with write access |
| Rate limits in memory: 10 questions per minute per client, 200 per day in total | `slowapi`; a Redis counter | One process, run locally: about 40 lines tested with a fake clock, no new dependency. The daily cap bounds what a forgotten open port can cost |
| The duty rate comes from the local HTS file | Ask the model; leave it out | The rate is data, not reasoning: the code's own `general` column, or its nearest ancestor's. The model only picks the code, which is validated against the HTS |
| The stage-8 run goes through the HTTP layer, in process (`rag-api`) | Call the classifier directly; a separate `uvicorn` | It exercises validation, serialization, errors and the pool, so the numbers describe the service. In process, the run's configuration is known without a config endpoint and no server has to be started first |
| Retrieval gate in CI: fail if hit@8 on dev drops more than 1 case below the published result | Recompute the baseline; rerun the LLM on every PR | Search alone is cheap (55 query embeddings) and deterministic enough; 1 case absorbs the query-embedding noise seen in stage 7. It refuses to run if the index was rebuilt since the baseline |
| API keys stay out of GitHub; the retrieval gate runs locally before a pull request that changes the search | Repository secrets, so the gate and the weekly dev run execute in CI | No key or database URL is stored outside the author's machine, and a public repository's workflows can't spend on them. CI still checks everything that needs no key (lint, types, unit and integration tests, the demo build); the workflow stays ready for forks that add their own secrets |
| Official MCP Python SDK 2.x (`MCPServer`) | FastMCP 2 as a separate package; LangChain's MCP adapters | It is the reference implementation of the protocol and ships an in-memory client for tests. LangChain's adapters connect an agent to MCP servers as a client; they do not build a server |
| stdio transport, local only | Streamable HTTP | The client starts the server itself, so there is no port, login or public endpoint to secure. Publishing is a stage 12 decision |
| `classify` exposed beside the three research tools | Only the agent's three tools; only `classify` | `classify` returns the answer that was measured (78% at 6 digits on test). The research tools let any client's model work with the same index, which is the reason to offer MCP at all |
| `get_ruling` serves any indexed ruling, with no "search first" gate | Keep the agent's gate | The gate keeps the agent's citations grounded within one question; an MCP session has no question boundary. Every indexed ruling is public and redacted, and the evaluation rulings are never indexed |
| Every tool catches its own errors and returns a generic message | Let the SDK report exceptions | The SDK would log the full traceback, which can contain the database URL or a key (rule 7). The client gets "unavailable" or an internal error with a request id; the log gets the exception class |
| The tool logic shared with the agent as stateless functions | A second copy for MCP | The agent and the MCP tools return the same text, so the agent's runs stay comparable and a fix lands in both |
| Traces record a failed step with its exception class, not its message (`RedactingCallbackHandler`) | Langfuse's handler as is | Langfuse stores `str(error)` as the status of a failed step, and a provider or database message can hold a key or part of the database URL (rule 7). The class says what failed; the detail stays out of an external service |

## Demo

| Decision | Alternatives considered | Why |
| :---- | :---- | :---- |
| A static demo page built from recorded answers | A hosted API or chat app; a notebook | A hosted service needs keys, a database and a budget open to the internet. The page needs none, and the recorder runs the real service once (`demo record`) |
| GitHub Pages, built by CI from the committed answers | Commit the built HTML; another host | The page is rebuilt from `demo/answers.json` on every push to main, so it can't drift from the code that renders it, and the build has no secret |
| No JavaScript; every recorded text escaped; a CSP that allows no script | Render passages as Markdown or HTML | Ruling text and model output are data, not markup. Links go only to CBP pages rebuilt from a validated ruling number |
| The examples are test cases the system answered correctly, labelled as selected and shown next to CBP's answer | Invented products; random test cases | A demo shows what the system does; the accuracy comes from the results table. Showing CBP's code makes each example checkable |
| A GIF made from page screenshots instead of a narrated video | A screen-recorded video | It is reproducible from a script, plays on the README, and weighs under 1 MB |

## Architecture and tooling

| Decision | Alternatives considered | Why |
| :---- | :---- | :---- |
| Own domain types and use case; LangChain interfaces (`BaseChatModel`, `BaseRetriever`) for model and retrieval; own `Protocol` only where LangChain has none | LangChain everywhere; pure ports and adapters | Decouples where it matters without re-wrapping abstractions that are already swappable |
| uv | pip + requirements.txt, Poetry | Cross-platform lockfile, manages the Python version, much faster in CI |
| Python 3.13 | Newest Python, 3.12 | Newest releases lag in wheels for the AI stack; 3.13 is stable and widely supported |
| Strict mypy | pyright, no type checker | Official Pydantic plugin; strict from day one is cheap, retrofitting it is not |
| ruff | flake8 + black + isort | One fast tool replaces three |
| Three test layers: unit, integration, evals | Everything in pytest | Unit tests are fast and free and run on every PR; evals cost money and are non-deterministic, so they run separately |
| CI integration tests run the real `docker-compose.yml` | GitHub service container | Tests the file users actually run; a broken Compose file fails CI |
| pgvector in Postgres | Qdrant, Azure AI Search | One database for vectors, full-text (hybrid search) and the tariff table; no cloud lock-in |
| psycopg 3 | psycopg2, asyncpg | Driver used by `langchain-postgres`; typed, with async support |
| A dependency enters when it is used | Install the whole stack on day 1 | Every locked dependency has a reason; LangChain arrives in stage 4 |
| Postgres healthcheck over TCP | Default `pg_isready` over the Unix socket | During init the server listens only on the socket, so a socket check reports "ready" before the extension exists |
| `.gitattributes` forcing LF | Git defaults on Windows | Init scripts with CRLF break inside Linux containers |
