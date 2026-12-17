# Architecture

The modules, what each one does and must not do, and the guard against evaluation leakage. [Back to the README](../README.md).

```mermaid
flowchart LR
    subgraph Offline["Offline"]
        RAW["data/raw<br/>CROSS rulings + HTS"] --> ING["ingestion<br/>parse → chunk → embed"]
        TEST["evals/index_exclusions.csv"] -. "excluded IDs" .-> ING
    end

    ING --> DB[("Postgres + pgvector<br/>chunks, embeddings,<br/>full-text index")]

    subgraph Online["Online"]
        API["api<br/>FastAPI"] --> UC["rag<br/>classify_product use case"]
        MCP["mcp_server<br/>stdio"] --> UC
        MCP --> RET
        UC --> RET["retrieval<br/>vector search (BaseRetriever)<br/>hybrid + rerank measured, not adopted"]
        UC --> LLM["LLM<br/>(BaseChatModel: Claude, or open-weight via NVIDIA)"]
        UC --> TAR["TariffLookup<br/>(own Protocol)"]
        RET --> DB
        TAR --> DB
    end

    UC --> OUT["ClassificationResult<br/>code or abstention + citations<br/>+ duty rate + disclaimer"]

    OBS["Langfuse<br/>traces, cost, latency"] -.-> UC
    EV["evals<br/>real model, scored"] --> UC
```

| Component | Does | Does not |
| :---- | :---- | :---- |
| `domain` | Problem types (`HTSCode`, rulings, results) and own interfaces (`TariffLookup`, `RulingRepository`) | Import database, HTTP or LLM code |
| `ingestion` | Select the kept rulings from the manifest, split each one into description, analysis and holding (or into fixed-size windows), redact the requester and refuse any ruling where personal data is left; add one document per current HTS chapter 85 line; embed every chunk and rebuild one collection in Postgres in a single transaction. **Refuses any ruling in `evals/index_exclusions.csv`** | Answer questions |
| `retrieval` | Search as a LangChain `BaseRetriever`, on a read-only connection: exact cosine search over one collection in pgvector (the search in use), plus Postgres full-text search, hybrid search (reciprocal rank fusion) and reranking (NVIDIA or Voyage), which were measured and not adopted. All are composed from one search spec shared by the evaluation and the classifier | Generate answers |
| `rag` | The use case: retrieve → prompt → LLM → validate output → attach citations and disclaimer. Holds the vector RAG classifier with its prompt and citation check, the LLM-only baseline with its own prompt, the answer schema and the check that a code exists in the HTS, cost from token counts, optional Langfuse tracing, and a catalog of models (Claude Haiku 5.5 and two open-weight models through NVIDIA) and one reader of stop reasons for both API formats | Know which database is behind retrieval |
| `agent` | A tool-using agent (`create_agent`) with three read-only tools: `search`, `hts_lookup` and `get_ruling`. Per-question state, a hard limit on model calls and a soft budget on tool calls; records each step for the process metrics | Write anything; serve rulings it has not found |
| `mcp_server` | The four read-only tools (`classify`, `search`, `hts_lookup`, `get_ruling`) over stdio for MCP clients, on the API's service and read-only role | Write anything; print to stdout, which carries the protocol |
| `api` | HTTP: input validation, rate limits, generic error responses, the duty rate looked up in the local HTS, citations with the retrieved passages. Refuses to start on a database role that can write | Hold business rules |
| `assembly` | The composition root: builds the search, model, prompt and HTS table once, for both the evaluation and the API, so they serve the same system | Answer questions itself |
| `evalset` | Build the dev and test sets from the collected rulings | Score anything |
| `evaluation` | Run a classifier over the dev or test set, score it (accuracy and citations) and compare runs; measure the search alone and pick the configurations worth an LLM run | Be imported by `rag`, `retrieval` or `api` |
| `evals/` | Run the real model against ground truth and compute metrics | Run on every pull request |

**Chain first, agent later:** classification always follows the same steps (search, decide, cite), so it is a fixed chain. An agent was built afterwards, to be kept only if it measurably beat the chain; it did not (see [results](results.md)).

**Observability:** each answer runs as one LangChain run, `classify_product`, with the search and the model call inside it, so Langfuse shows one question as one trace, grouped in a session per evaluation run or API request. Only Langfuse's own spans are exported: the Anthropic SDK also emits an OpenTelemetry span per call, which would show the call twice and double the trace's cost. Tracing is optional and never changes an answer, and a failed step reaches the trace as its error class only. The cost that counts is computed in code from the token counts; Langfuse's is a view of the same numbers. In the trace below, the search takes 4.0 s and the model 4.3 s, so retrieval is about half the latency; the prompt shows the description and the retrieved rulings in their own data blocks, apart from the instructions.

![A Langfuse trace of one question: classify_product (8.38 s) contains the vector search (4.01 s) and the Claude Haiku 5.5 call (4.33 s, $0.000846), with the prompt's product description and retrieved rulings on the right](langfuse-trace.png)

**Leakage guard:** rulings in the dev or test set never enter the search index, and neither do their near-duplicates or rulings that revoke or modify them, since those repeat the correct answer. Cited precedents stay: a ruling on a similar product is the evidence the assistant should find. The list is [`evals/index_exclusions.csv`](../evals/index_exclusions.csv).
