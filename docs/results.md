# Results and experiments

Every measured configuration, how the numbers are computed, and the experiments that chose (or rejected) each part of the system. [Back to the README](../README.md).

## Stages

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
- **Traceability:** every run is committed in [`evals/runs/`](../evals/runs/) with its predictions (ids and codes only), its metrics, the commit of the code and the SHA-256 of the set it used. A run on the test set is refused if the code has uncommitted changes.
- **Abstain reasons:** a classifier says why it gave no code: `out_of_scope` (the product is not in chapter 85), `invalid_code` (the model named a code the HTS does not have), `refused` or `unparsable`. The report counts them for in-scope and out-of-scope cases. An out-of-scope case is right whenever no code comes out, since that is what a user gets; the counts show when that happened for another reason than the model saying "not chapter 85".
- **Cost** is computed from the token counts the provider reports, at the list price recorded in the run's configuration; an answer that was billed but abstained still counts its cost.
- **The floors:** "most common code" always answers the code most frequent among the rulings left in the index. It scores 1 of 50, which shows that no single code dominates the evaluation sets.
- **The LLM-only baseline** beats the most-common floor on every level (McNemar p < 0.001 at 4, 6 and 8 digits). When it gives a valid code it is usually right (72% at 6 digits on test), but 20 of its 21 in-scope abstentions on test are codes the HTS does not have. On the dev set, 8 of 15 such codes had the right first 6 digits, and some were lines from older HTS editions (8539.50, split in 2022). Without retrieval the model knows the product but not the current schedule; that is what retrieval has to fix. On the dev set it scored 48% [34.8–61.5] at 6 digits.
- **Correct citation** counts the in-scope cases (all 50, like accuracy) whose answer is correct at 6 digits and cites at least one ruling whose own code agrees at 6 digits. Citation precision, reported by the run, is the share of all citations whose ruling agrees with the answered code. Citations are kept only if they name a ruling that was actually retrieved for that question.
- **Vector RAG (stage 6)** retrieves the 8 chunks nearest to the description and gives them to the same model as the baseline, as evidence in a delimited data block. On test it beats the LLM-only baseline at every level (6 digits: 19 cases gained, 1 lost, McNemar p < 0.0001). In-scope abstention falls from 42% to 6%: with the current HTS lines in front of it, the model stops inventing codes. Every citation it gives is checked: 39 of 41 name a ruling that assigns the answered code. 14 of its 39 correct answers cite no ruling. The prompt asks for no citation when no ruling supports the code, and on dev, where retrieval was measured, 15 of the 23 coded answers without a citation had an HTS line as their first matching chunk. On the dev set, where the configuration was chosen, it scored 82% [69.2–90.2] at 6 digits against 48% for the baseline.
- **Hybrid search and reranking (stage 7)** did not beat the vector search. The finalist, hybrid search reranked by Voyage `rerank-3`, scored exactly what vector RAG scored on dev: 82% [69.2–90.2] at 6 digits, 2 cases gained and 2 lost (McNemar p = 1.0). It cost 2.7 times more ($0.0019 against $0.0007 per question) and was slower (6.0 s against 4.7 s median). Vector RAG stays, and the test set was not run: it only reports a configuration that was chosen (see "Retrieval variants on dev" below).
- **The search index (stage 5)** holds 256 NY chapter 85 rulings (252 description, 144 analysis and 255 holding chunks) and the 982 current HTS chapter 85 lines: 1,633 chunks embedded with `nemotron-3.5-embed-1b` in about 2.5 minutes, at no cost. Four rulings were left out for possible personal data, and none of the 118 excluded rulings is in it. Its inputs, counts and ruling numbers are in [`data/manifest/index_sections__nemotron-3.5-embed-1b.json`](../data/manifest/index_sections__nemotron-3.5-embed-1b.json).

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
- **One finalist.** The runner-up is 3 cases behind on hit@8, so only `sections__voyage-4-large` over all sources goes on to the LLM run. Each result, with its collection's input hash and the code commit, is in [`evals/retrieval/`](../evals/retrieval/).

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
- Every result, with the reranker model, the fusion settings and the commit, is in [`evals/retrieval/variants/`](../evals/retrieval/variants/); the finalist's run is [`evals/runs/20261216-004129-rag-vector-dev/`](../evals/runs/20261216-004129-rag-vector-dev/).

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
- **Decision: the chain stays.** +4 points with 4 gained and 2 lost is p = 0.69, far from the bar (about 7 gained against at most 1 lost), and it costs 4.5 times as much per question with nearly twice the latency. The test set was not run (rule 9). In these two runs, the steps of tools asked for in the same turn were recorded in the order they finished, and a `get_ruling` could be served if its search finished first (run 1 read no ruling; run 2 read 3, each in a turn after a search). Both were fixed after the runs; the scores do not depend on step order. The runs are [`evals/runs/20261216-141542-rag-agent-dev/`](../evals/runs/20261216-141542-rag-agent-dev/) and [`evals/runs/20261216-142750-rag-agent-dev/`](../evals/runs/20261216-142750-rag-agent-dev/).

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
- The new Haiku run matched the stage-6 run (82%, 1 gained and 1 lost), the run-to-run noise against which the other two differences should be read. The runs are [`evals/runs/20261216-164818-rag-vector-dev/`](../evals/runs/20261216-164818-rag-vector-dev/), [`evals/runs/20261216-164827-rag-vector-dev/`](../evals/runs/20261216-164827-rag-vector-dev/) (Qwen) and [`evals/runs/20261216-164833-rag-vector-dev/`](../evals/runs/20261216-164833-rag-vector-dev/) (Nemotron).
