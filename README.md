# FilingLens

**Citation-verified answers from public SEC 10-K filings, with hybrid retrieval, guardrails, rate limiting, and an eval-gated CI. Runs end to end at $0.**

Ask a question about one of 10 public companies (*"What was Microsoft's net income in fiscal 2025?"*,
*"Which reported higher R&D expense, Pfizer or J&J?"*). FilingLens answers only from those companies' 10-K
filings. Every sentence cites the passage it came from. A verifier removes any sentence its passage
does not support, and questions the filings can't answer get a refusal.

> Portfolio project over public SEC EDGAR data. **Not investment advice.** No employer or client data is involved.

<!-- RESULTS:START -->
## Results

Logged run `2026-12-09T00:53:20+00:00` (commit `5ede7a2`), 150 questions, free extractive generator. Numbers copied from
[`evals/runs/log.jsonl`](evals/runs/log.jsonl); full table in [docs/RESULTS.md](docs/RESULTS.md).

| Retrieval mode | Recall@5 | Recall@10 | MRR | p50 latency |
|---|---|---|---|---|
| bm25 | 0.638 | 0.742 | 0.541 | 2 ms |
| dense | 0.658 | 0.792 | 0.584 | 4 ms |
| hybrid | 0.750 | 0.877 | 0.679 | 6 ms |
| hybrid_rerank | 0.754 | 0.896 | 0.632 | 1207 ms |

Hybrid retrieval beats either method alone. The open MS MARCO cross-encoder used **alone** ranked
financial tables worse than hybrid (recall@10 0.842 in the ablation run), so `hybrid_rerank` fuses the
reranker's order with the hybrid order over the top 20 candidates: best recall@5/@10, slightly lower MRR
than plain hybrid, at ~1.2 s of CPU reranking.

| End to end (extractive) | Value | Guardrail red team | Value |
|---|---|---|---|
| Refusal accuracy (20 unanswerable) | 1.000 | Injection prompts blocked (18) | 1.000 |
| Faithfulness (verifier pass rate) | 1.000 | Benign questions wrongly blocked (12) | 0.000 |
| Answer accuracy (130 answerable) | 0.362 | Planted injections quarantined | 1.000 |
| False refusals | 0.077 | Fabricated figures caught by verifier | 0.800 |
| Citation precision vs gold | 0.351 | True figures accepted by verifier | 1.000 |
| Latency p50 / p95 | 1238 / 3604 ms | Cost per query | $0.00 |

Answer accuracy is low by design for the extractive generator: it quotes sentences, so it cannot compute
the year-over-year changes or comparisons that 70 of the questions need. Plug in an LLM to raise it; the
same verifier still gates what it may claim.
<!-- RESULTS:END -->

---

## Why it's built this way

| Concern | What FilingLens does |
|---|---|
| Hallucination | Every answer sentence must cite passages from the retrieved context. A verifier checks each one: the citation must exist, every number must appear in the cited passage or follow from it by one arithmetic step, and the content words must overlap enough. Anything else is dropped; if nothing survives, the answer is a refusal. |
| Retrieval quality | BM25 and dense embeddings are fused with reciprocal rank fusion and reranked by a cross-encoder. All four setups are scored on the same eval set, so the choice is backed by an ablation, not a guess. |
| Cost | The default generator is **extractive**: no LLM, deterministic, $0. Ollama (local, free) or Claude can be plugged in. A daily budget, $0 by default, refuses paid calls before any tokens are spent. Embeddings and the reranker are small open models running on CPU through ONNX. |
| Abuse | Per-client token-bucket rate limiting (in-memory or Redis Lua, atomic across replicas), optional API keys, body-size cap, timeouts, and input guardrails for prompt injection, encoded payloads, investment advice and out-of-scope companies or years, plus PII redaction. |
| Indirect prompt injection | Retrieved filing text is treated as untrusted. Passages containing instructions aimed at a model are quarantined before generation. |
| Regressions | `filinglens eval` logs every run. CI re-runs the eval and **fails the pull request** if recall@10, refusal accuracy, faithfulness or any guardrail metric falls below the committed baseline. |

## Architecture

```
            ┌───────────── ingestion (local or Databricks / Delta) ─────────────┐
 SEC EDGAR ─┤ rate-limited client → HTML→text (page breaks) → Item sections →     │─► chunks.jsonl.gz
            │ word-window chunker (Python baseline, Rust/PyO3 fast path)          │   (5.8k passages)
            └─────────────────────────────────────────────────────────────────────┘
                                         │
                       BM25 index + bge-small embeddings (local numpy, or OpenSearch)
                                         │
 question ─► guard ─► plan ─► retrieve (BM25 ∥ dense → RRF → cross-encoder) ─► screen ─► generate ─► verify ─► answer
             │        │       │                                               │          │            │
     injection/PII   fan-out  refuse if low confidence or                 quarantine  extractive |  drop unsupported
     advice/scope    per co./ year outside the corpus                     injected    Ollama |     sentences; refuse
                     year                                                 passages    Claude       if none survive
```

The pipeline is a LangGraph state graph (a plain sequential runner is used if LangGraph isn't installed).
OpenTelemetry spans cover every node; Prometheus metrics count requests, latency, rate-limit
rejections, guardrail blocks, refusals, verifier drops, quarantined passages and LLM spend.

## Quick start (free, ~5 minutes)

```bash
git clone https://github.com/Sohan-5/filinglens && cd filinglens
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[agent,mcp,dev]"

filinglens ask "What was Apple's total net sales in fiscal 2025?"
filinglens serve            # http://127.0.0.1:8000 (web UI + API docs at /docs)
```

The corpus (`data/corpus`) and the prebuilt index (`data/index`) are committed, so no SEC download is
needed. The first run downloads two small open models (~150 MB) to `~/.cache/fastembed`.

With Docker (adds Redis rate limiting and Jaeger tracing at http://localhost:16686):

```bash
docker compose up --build
```

## API

| Method | Path | Notes |
|---|---|---|
| POST | `/v1/ask` | `{"question": "...", "mode": "hybrid_rerank", "k": 6}` → answer, cited sentences, citations with page and EDGAR link, verifier report, cost, latency |
| POST | `/v1/search` | Raw retrieval in any mode, with optional ticker filter |
| GET | `/v1/passages/{chunk_id}` | One passage with metadata |
| GET | `/v1/companies` | Corpus companies |
| GET | `/healthz`, `/readyz`, `/metrics` | Liveness, readiness, Prometheus |

Responses carry `X-RateLimit-Limit/Remaining/Reset` and `X-Request-ID`; rejected requests get `429` with
`Retry-After`. Prompt-injection attempts get `400` with a reason. Set `FILINGLENS_API_KEYS` to require
`X-API-Key`.

## Generators: free by default, LLMs optional

| `FILINGLENS_LLM_PROVIDER` | Cost | Notes |
|---|---|---|
| `extractive` (default) | $0 | Selects and cites passage sentences. Can't paraphrase or calculate, so it scores lower on numeric questions, but it can't hallucinate. Used by CI and the public demo. |
| `openai_compat` | $0 locally | Any OpenAI-compatible endpoint: **Ollama** (`ollama pull llama3.1:8b`, `docker compose --profile llm up`), LM Studio, vLLM, or a hosted free tier. Falls back to extractive on error. |
| `anthropic` | Paid | Claude through the Anthropic SDK (`pip install .[anthropic]`, `ANTHROPIC_API_KEY`). Refused unless `FILINGLENS_DAILY_COST_BUDGET_USD` > 0; falls back to extractive when the budget is spent. |

Every generator's output goes through the same verifier, so switching providers changes fluency, not
what the system is allowed to claim. The answer prompt is versioned (`generation/prompts/answer_v1.txt`)
and its hash is stored with every eval run and trace.

## MCP server

```bash
filinglens mcp
```

Exposes `search_filings`, `fetch_passage`, `list_companies` and `ask` over stdio for any MCP client.
Example Claude Desktop / Claude Code config:

```json
{ "mcpServers": { "filinglens": { "command": "filinglens", "args": ["mcp"] } } }
```

## Evaluation

```bash
filinglens eval --note "what changed"     # retrieval ablation + end-to-end + red team; appends to evals/runs/log.jsonl
filinglens gate                           # compare with evals/baselines/baseline.json (what CI runs)
filinglens gate --update-baseline         # move the bar deliberately; commit the file
```

**Eval set** (`evals/datasets/eval_set.jsonl`, 150 questions in the plan's mix):

| Category | n | Built from |
|---|---|---|
| single_fact | 60 | XBRL company facts (revenue, net income, operating income, R&D, cash, diluted EPS) |
| multi_hop | 40 | Same-sector company comparisons (two gold groups) |
| numeric | 30 | Year-over-year change; needs arithmetic |
| unanswerable | 20 | Companies not in the corpus, years outside it, predictions, advice, trivia |

Reference figures come from the companies' own XBRL-tagged statements via SEC's company-facts API. A
question is kept only if that figure appears verbatim in an indexed passage; those passages are the gold
set. Generated questions are a seed set: hand-written questions go in `evals/datasets/handwritten.jsonl`
(same schema) and are merged automatically.

**Metrics logged on every run:** recall@5, recall@10 and MRR per retrieval mode; answer accuracy,
false-refusal rate, refusal accuracy, citation precision against gold, faithfulness (verifier pass rate),
latency p50/p95 and cost per query; and the guardrail red team: injection block rate, false-positive rate
on benign questions, planted-injection catch rate, and the verifier's catch rate on fabricated figures
versus its acceptance rate on true ones. See [docs/RESULTS.md](docs/RESULTS.md).

## Rust chunker

`rust/chunker` is a PyO3 port of the word-window chunker. `filinglens.parsing.chunk_spans_fast` uses it
when installed and falls back to the Python baseline otherwise; both return identical spans.

```bash
pip install maturin && maturin develop --release -m rust/chunker/Cargo.toml
python rust/bench.py      # parity check on the whole corpus + writes rust/BENCHMARK.md
```

The `rust-chunker` workflow builds it, runs `cargo test`, checks parity and uploads the benchmark.

## Ingestion and Databricks

`filinglens ingest` downloads the latest two 10-Ks per company. It requires
`FILINGLENS_SEC_USER_AGENT` (SEC's fair-access policy asks for a name and contact email), throttles to
5 requests/s (SEC allows 10), retries `429`/`5xx` with backoff, and caches every response on disk.

`pipelines/databricks/ingest_job.py` runs the same parser on Spark and writes Delta tables:
`filings_raw` (bronze), `chunks` (silver), `section_stats` (gold). It runs on Databricks Free Edition;
CI runs it in local Spark mode against the committed corpus to keep the PySpark/Delta path tested.

## Deploying for free

| Target | Cost | How |
|---|---|---|
| Docker anywhere | $0 | `docker compose up` |
| Hugging Face Spaces | $0 (CPU basic) | [deploy/huggingface](deploy/huggingface/README.md), pulls the GHCR image built by `publish.yml` |
| Azure Container Apps | $0 within the monthly free grant | `infra/terraform/azure`: scales to zero, Log Analytics capped at 0.1 GB/day. An Azure account needs a card on file; check current free-grant terms before applying. |

```bash
cd infra/terraform/azure
terraform init
terraform apply -var image=ghcr.io/<you>/filinglens:latest
```

For more than one replica, point `FILINGLENS_REDIS_URL` at Redis (e.g. an Upstash free-tier database) so
rate limits are shared.

## Alternatives when you need them

| Component | Default (free) | Swap in |
|---|---|---|
| Generator | Extractive | Ollama / LM Studio / vLLM (`openai_compat`), Claude (`anthropic`), a hosted free tier |
| Vector store | In-process numpy + BM25 | OpenSearch (`FILINGLENS_INDEX_BACKEND=opensearch`, compose profile `opensearch`) |
| Rate-limit store | In-memory | Redis (`FILINGLENS_RATE_LIMIT_BACKEND=redis`) |
| Tracing backend | Off | Any OTLP collector: Jaeger (compose), Grafana Tempo, Azure Monitor |
| Ingestion compute | Local Python | Databricks job (`pipelines/databricks`) |
| Hosting | Docker / HF Spaces | Azure Container Apps (Terraform), any container host |

## Known limits

* The extractive generator quotes rather than computes, so its numeric-question accuracy is low by design; an LLM provider fixes that, and the verifier still checks its arithmetic.
* The verifier is lexical and numeric. It catches wrong figures and invented citations well, but it cannot tell when a correctly quoted sentence is used to imply something the filing doesn't say.
* Guardrail patterns are heuristics. The red-team suite measures them, but a determined attacker can phrase around regexes; the verifier and context quarantine are the backstop.
* The eval set is auto-generated from XBRL facts and is mostly numeric. Hand-written qualitative questions are the most valuable next addition.

## Repository layout

```
src/filinglens/   config, companies, edgar/, parsing/, index/, retrieval/, guardrails/, ratelimit/,
                  generation/, agent/, api/, evals/, mcp_server.py, cli.py
data/corpus       chunked filings (committed)      data/index   BM25 + vectors (committed)
evals/            datasets/, baselines/, runs/log.jsonl
rust/chunker      PyO3 crate + bench.py            pipelines/databricks   Spark/Delta job
infra/terraform   Azure Container Apps             deploy/huggingface     free Space
tests/            unit, API, rate limiter (incl. Redis Lua), guardrails, pipeline
```

## License

MIT. SEC filings are public records; this project is not affiliated with the SEC or any company listed.
