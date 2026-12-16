# Data and evaluation sets

Where the rulings and the tariff schedule come from, how they were collected, and how the dev and test sets were built. [Back to the README](../README.md).

## Sources

| Source | What it is | Use |
| :---- | :---- | :---- |
| [CBP CROSS](https://rulings.cbp.gov/) | US Customs classification rulings: each describes a product and states its correct code | Search corpus **and** ground truth for evaluation |
| [USITC HTS](https://hts.usitc.gov/) | US Harmonized Tariff Schedule, in structured form | Duty-rate lookup; checking that ground-truth codes exist |

**Why US data, and why 6 digits matter:** the first 6 digits of a tariff code are the **Harmonized System**, shared by 200+ countries (including Brazil's NCM). Digits 7–10 are national. The headline metric is therefore 6-digit accuracy, which transfers beyond the US.

## Data collection

The collection gathers US Customs rulings for chapter 85 (electrical machinery and electronics) and the tariff schedule, reproducibly and politely.

```bash
# 1. Save CROSS search results from the browser (CSV export or page) into data/raw/cross_search/
uv run python -m tariff_classifier.sources fetch-hts        # HTS chapter 85 + yearly basic editions
uv run python -m tariff_classifier.sources collect-rulings  # seeds, then the rulings they cite
uv run python -m tariff_classifier.sources coverage         # rebuild the manifest from disk only
```

- **Discovery without scraping.** CROSS search is protected by reCAPTCHA, so the collector never calls it and never enumerates ruling numbers. It starts from ruling numbers saved in the browser, fetches each one from the public `GET /api/ruling/{number}` endpoint, and follows the links that kept rulings make to other rulings (citations, revocations, modifications). One request per second, retries included.
- **Resumable.** Every response is cached on disk (404s too), so a rerun continues where the last one stopped and spends no requests on what it already has.
- **What is committed, and what is not.** Ruling texts name the people and companies who asked for them, so raw files stay in `data/raw/` (gitignored). The repository holds [`data/manifest/`](../data/manifest/): one row per ruling with numbers, dates, codes, links and the SHA-256 of the raw file, plus the HTS provenance and a [coverage report](../data/manifest/coverage.md).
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

Kept rulings concentrate where imports of electronics do: 8543 (other electrical apparatus, 71), 8544 (cables, 49), 8518 (audio, 46), 8507 (batteries, 24), 8537 (control panels, 22), 8517 (communication devices, 21) and 8536 (connectors and switches, 20). Headings with fewer than 5 kept rulings are flagged in the [coverage report](../data/manifest/coverage.md); questions about them test abstention. Recent rulings rarely cite others within the date range, so almost every kept ruling came from the seeds. The corpus is larger than the 50–100 rulings first planned; which rulings go into the test set and the index is decided, with numbers, when the evaluation sets and the index are built.

## Evaluation sets

The evaluation sets hold out the questions the assistant is scored on, and the list of rulings the search index must never contain.

```bash
uv run python -m tariff_classifier.evalset build   # select, draft, and publish once every case is reviewed
```

- **What a case is.** The question is the paragraph in which CBP describes the product, cut before the first sign of its reasoning (a tariff code, a heading, a legal note, a reference to another ruling). Requester names are replaced with `[requester]` (13 of 110 cases); brand names stay, because a real user would include them. The expected answer is the ruling's tariff code.
- **Two sets.** [`evals/dev.jsonl`](../evals/dev.jsonl) (55 cases) is used to compare and tune configurations. [`evals/test.jsonl`](../evals/test.jsonl) (55 cases) is run only to report the configuration already chosen, so the reported number was not used to pick it.
- **Out-of-scope cases.** Each set has 5 rulings classified in chapter 84 (machinery) or 90 (instruments), the chapters whose products are most easily mistaken for chapter 85 ones. Their expected answer is `null`: the assistant should abstain.
- **Selection.** Seeded (reproducible) and stratified by heading in proportion to the candidates, one case per group of near-duplicates. All cases from one requester go to the same set. The script writes [`evals/review.csv`](../evals/review.csv); every case was then read before publishing. One was dropped because redaction removed a product word, and its replacement was edited to remove a tariff term that gave away the heading. `review.csv` records each decision.
- **`index_support`.** Each in-scope case records how many kept rulings of its heading stay in the index (median 15). 30 cases have fewer than 5 and 5 have none: these measure what the assistant does with little evidence.

| Step | In scope (ch. 85) | Out of scope (ch. 84, 90) |
| :---- | ----: | ----: |
| Candidates: one product code, valid in today's schedule and in its year's, in force | 304 | 68 |
| Description extracted cleanly (30–400 words, no reasoning) | 247 | 40 |
| After the cap of 3 per requester | 176 | 39 |
| **Selected** (dev + test) | **50 + 50** | **5 + 5** |

The 100 in-scope cases cover 33 headings, led by 8543 (23), 8544 (9), 8517 (7) and 8537 (7). One requester filed 57 of the 247 usable rulings, which is why the cap exists.

**Index exclusions:** the 110 cases plus 8 near-duplicates of them, 118 rulings in all. Near-duplicates are rulings whose sets of 8-word sequences have a Jaccard similarity of at least 0.7 (shared sequences divided by all distinct sequences of the two texts); CBP often issues nearly identical rulings for variants of one product. No collected ruling revokes or modifies a case.
