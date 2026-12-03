# high-value-invoice-validation-rag

A local, CPU-only retrieval-augmented generation (RAG) system that answers questions about
**high-value purchase receipts** with **cited, grounding-checked** answers. Every component runs on
a laptop CPU: no GPU, no hosted API.

- **Scope:** only receipts at or above a configurable percentile of all totals are indexed
  (default: the top 25 %).
- **Retrieval:** deterministic metadata filters (vendor, date, amount) → dense search (Qwen3
  embeddings, embedded Qdrant) + BM25 (SQLite FTS5) → Reciprocal Rank Fusion → cross-encoder
  reranking (bge-reranker-base).
- **Answering:** a local Qwen3 model (via Ollama, or any OpenAI-compatible server such as vLLM)
  returns schema-constrained JSON `{answer, citations, found}`, validated with Pydantic. Every
  number and date in the answer must appear in a cited receipt, otherwise the model gets one
  retry and then the answer is "could not verify".

Every number in this README was measured on the hardware listed under
[Measured performance](#measured-performance). Nothing is estimated.

> **Status.** Milestones M0–M7 are built and tested: data, indexes, retrieval, multi-query,
> grounded answering, a CLI, an HTTP API with JSON logs and Prometheus metrics, the test-quality
> gates, and a measured evaluation with ablations. The Dockerfile and Compose file are written
> but **not verified**: no Docker daemon was available to build or run them. Still to come:
> VERIFICATION.md with a clean-room run (M8).

---

## Contents

- [How it works](#how-it-works)
- [Data](#data)
- [Quick start](#quick-start)
- [Command-line usage](#command-line-usage)
- [HTTP API](#http-api)
- [Docker (not verified)](#docker-not-verified)
- [Configuration](#configuration)
- [Pipeline details](#pipeline-details)
- [Measured performance](#measured-performance)
- [Evaluation](#evaluation)
- [Testing](#testing)
- [Known limitations](#known-limitations)
- [Project layout](#project-layout)
- [Licences and attribution](#licences-and-attribution)

---

## How it works

```
                SROIE (987 receipts)
                       │  scripts/download_data.py  (labels + OCR text only, no images)
                       ▼
             data/raw/sroie.jsonl
                       │  invoice-rag load
                       ▼
   SQLite `records` (all 987) ── is_high_value = total ≥ P75 of all non-null totals
                       │  invoice-rag index        (incremental, keyed on content hash
                       │                             + embedding model/revision/token cap)
            ┌──────────┴───────────┐
            ▼                      ▼
   Qdrant (embedded)        SQLite FTS5 (BM25)
   Qwen3-Embedding-0.6B     same serialised text
   1024-d, cosine
            │                      │
question ─► filters (vendor / date / amount, deterministic, no model)
            │   └── no indexed record passes → empty result → "not found"
            ├─ (optional) multi-query: qwen3:1.7b writes 3 paraphrases
            ▼                      ▼
     dense top 20             BM25 top 20         (per query, inside the filter)
            └──────────┬───────────┘
                       ▼
          Reciprocal Rank Fusion (k = 60)  → top 20 candidates
                       ▼
          bge-reranker-base cross-encoder  → top 3
                       ▼
          qwen3:4b, JSON schema, temperature 0, thinking off
                       ▼
          Pydantic validation + grounding check ──fail──► one retry ──fail──► "could not verify"
                       ▼
          {answer, citations[record ids], found}
```

## Data

**SROIE**: the scanned-receipt dataset from the ICDAR 2019 competition "Scanned Receipt OCR and
Information Extraction". It has 987 Malaysian receipts (626 train + 361 test). Each comes with
key fields (company, date, address, total) and the OCR text lines.

| | |
|---|---|
| Source used | Hugging Face mirror [`jsdnrs/ICDAR2019-SROIE`](https://huggingface.co/datasets/jsdnrs/ICDAR2019-SROIE), pinned to revision `bffe40c26759f3376ec2b3ae9031dbba54cd587c` |
| Licence | **CC-BY-4.0**, as stated in the mirror's licence files |
| Original | ICDAR 2019 SROIE competition (Huang et al.), `rrc.cvc.uab.es` |
| Not verified | The official RRC site failed TLS verification ("unable to verify the first certificate") from this machine, so the original terms could not be read; the licence above is the mirror's statement |

**The dataset is never committed.** `scripts/download_data.py` downloads the two parquet files
(510 MB, mostly images) into a temporary folder and keeps only `{key, split, entities, words}`. It
writes `data/raw/sroie.jsonl` (1.01 MB, sha256
`fdfe8242631c0c4592b41acc753fd27fe9c390124e1e5bed5623507b7cd79a1e`) and deletes the temporary
folder. `data/` is git-ignored.

### How records are normalised

| Field | Rule |
|---|---|
| `id` | the SROIE file key (e.g. `X51005663297`); all 987 kept, including two byte-identical receipts |
| `vendor` | the labelled company string, unchanged |
| `date` | ISO `YYYY-MM-DD`. Numeric dates are read **day-first** (Malaysian convention). A date impossible day-first (`4/22/2018`) is read month-first, with a warning (3 receipts). 8-digit dates: `YYYYMMDD` if it starts with 19/20 and is valid, else `DDMMYYYY`. Two-digit years → 20yy. Unparseable → `null` with a warning (0 receipts). The label is kept in `raw_date` |
| `total` | float; `RM`/`$` prefixes and thousands separators removed; negatives (3 credit notes) kept. Unparseable/empty → `null` (1 receipt) |
| `currency` | constant `MYR` (every SROIE receipt is Malaysian) |
| `line_items` | `[]`: SROIE has no item labels. The cleaned OCR text is stored in `ocr_text` and indexed |

Each record is serialised for both indexes as a structured header followed by the cleaned OCR body:

```
Vendor: BEYOND BROTHERS HARDWARE | Date: 2018-02-05 | Total: MYR 63.60 | Address: ...
<OCR lines>
```

### High-value scope

The threshold is the configured percentile of all non-null totals, using linear interpolation
(the same as `numpy.percentile`). Null totals are excluded and are never high-value. Negative
totals stay in the population because they are real amounts.

At the default P75 the threshold is **MYR 63.5375**, and **247 of 987** receipts (134 distinct
vendors) are high-value. Excluding the negatives would move the threshold to 63.70 and drop one
receipt. Only these 247 records ever reach the vector index, the BM25 index, the reranker or the
LLM.

## Quick start

Requirements: Linux or macOS, [uv](https://docs.astral.sh/uv/),
[Ollama](https://ollama.com) (tested with 0.13.5). Disk used on the test machine: Python
environment 1.5 GB, embedding model 1.2 GB, reranker 1.1 GB, plus the two Ollama models (2.5 GB
and 1.4 GB, as listed by Ollama). Peak memory is given under
[Measured performance](#measured-performance).

```bash
# 1. Python 3.13 environment with CPU-only PyTorch (pinned in pyproject.toml / uv.lock)
uv sync

# 2. Data: downloads SROIE, keeps labels + OCR text, deletes the parquet/images
uv run python scripts/download_data.py

# 3. Parse into SQLite and flag high-value receipts
uv run invoice-rag load

# 4. Embed and index the high-value receipts (first run downloads Qwen3-Embedding-0.6B, 1.2 GB)
uv run invoice-rag index

# 5. Local LLMs
ollama pull qwen3:4b      # answers   (2.5 GB, Q4_K_M)
ollama pull qwen3:1.7b    # multi-query paraphrases (1.4 GB), only used when RAG_MULTI_QUERY=true

# 6. Ask
uv run invoice-rag ask "What was the total at BEYOND BROTHERS HARDWARE?"
```

The embedding and reranker models are pinned to exact Hugging Face revisions. After the first
download, set `HF_HUB_OFFLINE=1` to run fully offline. Without it, loading a model still sends
HEAD requests to the Hub, even with a pinned revision.

## Command-line usage

| Command | What it does |
|---|---|
| `invoice-rag load` | Parse `data/raw/sroie.jsonl` into SQLite (upsert by id), recompute the threshold, flag high-value records; prints counts and the threshold |
| `invoice-rag index` | Make Qdrant and FTS5 match the current high-value set: embed only new/changed records, delete records no longer high-value; prints a sync report |
| `invoice-rag search "<question>"` | Filters + hybrid retrieval + rerank; prints the filters, the hits with RRF and rerank scores, and per-stage timings |
| `invoice-rag ask "<question>"` | Full pipeline; prints `status`, `answer`, `citations`, `found`, attempts, grounding problems, the queries searched, the retrieved ids and timings |

`ask` returns one of four statuses:

| `status` | Meaning | `found` | `citations` |
|---|---|---|---|
| `answered` | schema-valid and grounded | `true` | ids of the cited receipts |
| `not_found` | no indexed receipt passed the filters, or the model said the receipts don't answer the question | `false` | `[]` |
| `could_not_verify` | the answer failed validation or grounding twice | `false` | `[]` |
| `llm_error` | the LLM server failed twice (timeout, connection, HTTP error) | `false` | `[]` |

Results are printed as JSON on stdout; logs are JSON lines on stderr.

## HTTP API

```bash
uv run uvicorn --factory invoice_rag.api:create_app --host 127.0.0.1 --port 8000 --workers 1
```

Always run **one process** (`--workers 1`): embedded Qdrant holds a folder lock. Don't run
`invoice-rag` commands against the same `data/` while the API is up.

| Endpoint | Request | Response |
|---|---|---|
| `POST /query` | `{"question": "...", "multi_query": true\|false (optional)}`; question 1–1000 characters after trimming, unknown fields rejected | `{request_id, status, answer, citations, found, sources[{record_id, vendor, date, total, currency}], attempts, timings_ms}`. `503` if no index exists yet |
| `POST /ingest` | a JSON **list** (1–1000) of SROIE rows `{key, split, entities: {company, date, address, total}, words: [...]}`. `key` matches `[A-Za-z][A-Za-z0-9_-]{0,63}` (SROIE keys start with `X`), `split` `[A-Za-z0-9_-]{1,64}`; non-blank `company`; at most 500 words of 200 characters and 5,000 OCR characters per row (real SROIE rows: ≤ 153 words, ≤ 1,228 characters); body ≤ 8 MiB (`413` above); unknown fields rejected. `422` if, after the ingest, no record at all would have a parseable total (nothing is written) | the sync report: `{request_id, received, upserted, threshold, high_value, embedded, vectors_deleted, fts_upserted, fts_deleted, embed_seconds, total_seconds}` |
| `GET /health` | | `200` with `status: "ok"`, or `503` with `"degraded"`; record / high-value / indexed counts, threshold, `index_ready`, and the LLM server's reachability and missing models |
| `GET /metrics` | | Prometheus text format |

- **One worker thread.** All SQLite, Qdrant and model work runs on a single
  `ThreadPoolExecutor(max_workers=1)` created by the FastAPI lifespan. Concurrent `/query` and
  `/ingest` requests **queue** for it; with answers taking minutes on CPU, a client should allow
  for the queue in its timeout. `/health` and `/metrics` never wait: they read counts cached at
  startup and after each ingest, and `/health` asks the LLM server for its model list with a 3 s
  timeout.
- **Validation errors** are `422` with `{detail: [{type, loc, msg}], request_id}`; the
  submitted input is never echoed back.
- **`/ingest`** upserts the rows, recomputes the threshold over all records, and syncs both
  indexes. It is not atomic: if the sync fails partway, SQLite keeps the new rows and threshold,
  the request returns `500`, and `/health` reports `degraded` (indexed ≠ high-value) until a
  later ingest or `invoice-rag index` completes the sync. The threshold can move, so receipts that were not in the request can enter or leave
  the high-value set; `embedded` and `vectors_deleted` include them. Newly ingested vendors become
  filterable immediately.
- **Health is `ok`** only when an index exists, every high-value record is indexed, the LLM
  server answers, and the answer model is present. A missing rewrite model is listed but only
  disables multi-query.
- **Shutdown.** On SIGTERM/SIGINT uvicorn lets in-flight requests finish, then the lifespan
  closes Qdrant (releasing its lock) and SQLite on the worker thread.
- **Request ids.** Each response carries `X-Request-ID`. A client-supplied value matching
  `[A-Za-z0-9._-]{1,64}` is kept, anything else is replaced with a random id.
- **Logs** are JSON lines on stderr, including uvicorn's own: `ts`, `level`, `logger`, `msg`,
  `request_id`, plus fields such as `status`, `citations`, `timings_ms`, `route`, `status_code`,
  `duration_ms`. The question text is logged only at `DEBUG`.
- **Metrics:**
  - `invoice_rag_http_requests_total{method,route,status}` and
    `invoice_rag_http_request_duration_seconds{route}` (includes time queued);
  - `invoice_rag_queries_total{status}`, `invoice_rag_stage_duration_seconds{stage}` (filters,
    embed, dense, bm25, fuse, rerank, multi_query, retrieve, llm);
  - `invoice_rag_ingested_rows_total`, `invoice_rag_worker_jobs` (running plus queued);
  - `invoice_rag_records`, `invoice_rag_high_value_records`, `invoice_rag_indexed_vectors`;
  - the client library's process metrics, e.g. `process_resident_memory_bytes`.

Real output: the API on the full index (247 high-value receipts), Ollama cache cleared first:

```text
$ curl -s localhost:8000/health
{"status":"ok","records":987,"high_value":247,"indexed":247,"threshold":63.5375,"index_ready":true,
 "llm":{"backend":"ollama","reachable":true,"models_missing":[],"error":null}}

$ curl -s -H 'X-Request-ID: readme-demo-1' -H 'content-type: application/json' \
    -d '{"question": "What was the total at BEYOND BROTHERS HARDWARE?"}' localhost:8000/query
{"request_id": "readme-demo-1", "status": "answered",
 "answer": "The total at BEYOND BROTHERS HARDWARE was MYR 599.45 on 2018-03-14, MYR 67.85 on 2017-11-10, and MYR 63.60 on 2018-02-05.",
 "citations": ["X51005663297", "X51005675914", "X51005677339"], "found": true,
 "sources": [{"record_id": "X51005663297", "vendor": "BEYOND BROTHERS HARDWARE", "date": "2018-03-14", "total": 599.45, "currency": "MYR"},
             {"record_id": "X51005675914", "vendor": "BEYOND BROTHERS HARDWARE", "date": "2017-11-10", "total": 67.85, "currency": "MYR"},
             {"record_id": "X51005677339", "vendor": "BEYOND BROTHERS HARDWARE", "date": "2018-02-05", "total": 63.6, "currency": "MYR"}],
 "attempts": 1,
 "timings_ms": {"filters": 35.26, "embed": 135.44, "dense": 2.5, "bm25": 3.59, "fuse": 0.14,
                "rerank": 834.72, "multi_query": 0.0, "retrieve": 1011.65, "llm": 139041.64}}

$ curl -s -H 'content-type: application/json' -d '{"question": ""}' localhost:8000/query     # HTTP 422
{"detail":[{"type":"string_too_short","loc":["body","question"],"msg":"String should have at least 1 character"}],"request_id":"5b3beb3b87444a2b8e5bd025d7dd7f95"}
```

The server log line for that query (stderr, one JSON object per line):

```json
{"ts": "2026-12-01T08:34:17.673+00:00", "level": "INFO", "logger": "invoice_rag.pipeline", "msg": "query complete", "request_id": "readme-demo-1", "status": "answered", "citations": ["X51005663297", "X51005675914", "X51005677339"], "timings_ms": {"filters": 35.26, "embed": 135.44, "dense": 2.5, "bm25": 3.59, "fuse": 0.14, "rerank": 834.72, "multi_query": 0.0, "retrieve": 1011.65, "llm": 139041.64}}
```

Measured on that run:
- startup, both models loaded from the local cache: 7.1 s;
- the `/query` above: 140 s wall;
- `process_resident_memory_bytes`: 3.85 GB;
- on SIGTERM the server logged "shutdown complete: Qdrant and SQLite closed", and the Qdrant
  folder could be opened again immediately afterwards.

## Docker (not verified)

`Dockerfile` and `docker-compose.yml` describe an API container that uses the host's data, model
cache and Ollama. **They have never been built or run**: no Docker daemon was available on the
development machine. Only `docker compose config` was run, which parses the Compose file.

```bash
docker compose up --build
```

- The image installs the locked dependencies with uv (CPU-only torch), runs as a non-root user
  (uid 1000) and starts the uvicorn command above. Models are not baked in.
- `./data` is mounted at `/app/data` (prepare it on the host first: download, `load`, `index`),
  and `~/.cache/huggingface` at `/hf` with `HF_HUB_OFFLINE=1`.
- The LLM is the **host's Ollama**, reached at `http://host.docker.internal:11434`;
  `extra_hosts: host.docker.internal:host-gateway` makes that name resolve on Linux.
- **Ollama listens on `127.0.0.1` by default, which a container cannot reach.** The host
  service must also listen on the Docker bridge, for example by setting
  `OLLAMA_HOST=0.0.0.0:11434` on the Ollama service (`sudo systemctl edit ollama`) and
  firewalling port 11434 from other machines.
- Memory limit 6 GB.
- **Stopping:** uvicorn's `--timeout-graceful-shutdown 330` waits for in-flight requests, then
  cancels them. A job already running on the worker still completes, which can take up to about
  900 s: a rewrite plus 2 answer attempts at the 300 s LLM timeout. Only then does the lifespan
  close Qdrant and SQLite. `stop_grace_period: 21m` covers 330 + 900 s, so Docker does not
  SIGKILL the container before that.

## Configuration

All settings live in [`src/invoice_rag/config.py`](src/invoice_rag/config.py). Every field can be
overridden with an environment variable carrying the `RAG_` prefix, or with a `.env` file.

| Variable | Default | Purpose |
|---|---|---|
| `RAG_RAW_JSONL` | `data/raw/sroie.jsonl` | input of `load` |
| `RAG_DB_PATH` | `data/invoices.db` | SQLite: records, meta, FTS5 |
| `RAG_QDRANT_PATH` | `data/qdrant` | embedded Qdrant folder |
| `RAG_HIGH_VALUE_PERCENTILE` | `75` | threshold percentile, 0 < p < 100 (`load` then `index` to apply) |
| `RAG_EMBED_MODEL` / `RAG_EMBED_REVISION` | `Qwen/Qwen3-Embedding-0.6B` / `97b0c614…` | embedder, same for documents and queries |
| `RAG_EMBED_MAX_SEQ_LENGTH` | `1024` | token cap; the longest high-value receipt is 954 tokens |
| `RAG_EMBED_BATCH_SIZE` | `1` | fastest measured on the test CPU |
| `RAG_RERANK_MODEL` / `RAG_RERANK_REVISION` | `BAAI/bge-reranker-base` / `2cfc18c9…` | cross-encoder |
| `RAG_TOP_K_DENSE` / `RAG_TOP_K_BM25` | `20` / `20` | candidates per retriever per query |
| `RAG_RRF_K` | `60` | RRF constant |
| `RAG_RERANK_CANDIDATES` | `20` | fused candidates sent to the reranker (its cost grows with this) |
| `RAG_RERANK_TOP_N` | `3` | receipts kept after reranking and shown to the LLM. Each full receipt adds ~460 prompt tokens (median), read at ~20 tokens/s on the test CPU |
| `RAG_MULTI_QUERY` | `false` | multi-query expansion on/off |
| `RAG_N_QUERIES` | `3` | number of paraphrases |
| `RAG_LLM_BACKEND` | `ollama` | `ollama` (native `/api/chat`) or `openai` (any `/v1/chat/completions` server, e.g. vLLM) |
| `RAG_LLM_BASE_URL` | `http://localhost:11434` | LLM server |
| `RAG_ANSWER_MODEL` / `RAG_REWRITE_MODEL` | `qwen3:4b` / `qwen3:1.7b` | model names as the server knows them |
| `RAG_LLM_TEMPERATURE` / `RAG_LLM_SEED` | `0.0` / `0` | deterministic decoding |
| `RAG_LLM_NUM_CTX` | `8192` | Ollama context window: room for up to 5 receipts of ~950 tokens plus the prompt and one retry |
| `RAG_LLM_TIMEOUT_S` | `300` | per-request timeout; 3 full receipts measured 135 s on the test CPU |
| `RAG_LOG_LEVEL` | `INFO` | JSON log level (`DEBUG` adds the question text) |

Switching to vLLM, for example:

```bash
RAG_LLM_BACKEND=openai RAG_LLM_BASE_URL=http://localhost:8000 \
RAG_ANSWER_MODEL=Qwen/Qwen3-4B uv run invoice-rag ask "..."
```

The OpenAI-compatible client sends `response_format: {type: json_schema}` and
`chat_template_kwargs: {enable_thinking: false}` (read by vLLM). It is integration-tested against
Ollama's own `/v1` endpoint; it has not been run against vLLM.

## Pipeline details

### Embeddings: Qwen3-Embedding-0.6B
- Loaded with sentence-transformers at a pinned revision, on CPU, in **float32**. The checkpoint
  is bf16, but this CPU has no native bf16, where bf16 measured 4.3× slower with per-document
  cosine ≥ 0.998 against fp32.
- **Queries** get the model's own instruction prompt (`Instruct: Given a web search query,
  retrieve relevant passages that answer the query\nQuery:`); **documents get no prompt**. Every
  vector is L2-normalised.
- The model name, revision and token cap are stored in every point's payload. At query time the
  retriever refuses to run (`EmbeddingVersionMismatch`) if the query embedder differs from what
  the index was built with.

### Indexes and incremental sync
- **Qdrant, embedded (local) mode**, one collection, cosine distance, point id = `uuid5(SROIE
  id)`. The embedded client holds a file lock, so only one process can open the folder. Every
  open is wrapped in `closing()` so the lock is always released.
- **Embedded Qdrant runs exact (brute-force) search.** qdrant-client's local mode scores every
  vector with numpy; the HNSW settings (`m=16, ef_construct=100`) are stored on the collection
  but only a Qdrant *server* uses them. With 247 vectors, exact search is at least as accurate as
  HNSW.
- **SQLite FTS5** table `records_fts(id, content_hash, text)` for BM25, in the same database.
- `index` compares the wanted set with what is stored, keyed on (content hash, embedding model,
  revision, token cap):
  - it embeds only new or changed records;
  - it deletes records that are no longer high-value;
  - changing the percentile or the token cap re-indexes exactly what is needed.

### Deterministic filters ([`filters.py`](src/invoice_rag/filters.py))
- **Vendor.** The question and every vendor name are normalised: upper case, parenthesised
  branch tags removed, trailing `SDN BHD`/`BHD`/`S/B`/`CO` removed, spaced initials joined. So
  `MR. D. I. Y. (KUCHAI) SDN BHD` → `MR DIY`. A vendor matches when:
  - its normalised name appears as whole words in the question;
  - or it equals a run of question words with the spaces removed (`99 speedmart`);
  - or it fuzzily equals a run of question words: `difflib` ratio ≥ 0.85 overall *and* ≥ 0.8
    per word, for names of 5+ characters.

  Names made only of generic words (`THE STORE`) are never matched. **All matching variants are
  OR'ed.** Vendors are matched against **all 987** records, so a question about a vendor that only
  has below-threshold receipts gets an empty result instead of a look-alike receipt.
- **Date.** A full date (ISO, `12/03/2018`, `12 March 2018`, `March 12, 2018`) gives that day,
  `March 2018` gives the month, and `in 2017` gives the year. Several dates give the span covering
  all of them.
- **Amount.**
  - `over/above/more than/greater than/exceeding X` → `>`, and `at least` → `>=`;
  - `under/below/less than/cheaper than` → `<`, and `at most` → `<=`;
  - `between X and Y` is inclusive;
  - an exact `RM 63.60` or `63.60` matches ±0.005;
  - text read as a date is never read as an amount.
- Filters become one parameterised SQL query over high-value records. The resulting ids restrict
  Qdrant (`HasIdCondition`) and FTS5 (`id IN …`). **If no indexed record passes, retrieval returns
  nothing and the filter is never dropped.**

### Hybrid retrieval, fusion, reranking ([`retrieve.py`](src/invoice_rag/retrieve.py))
- Dense top 20 and BM25 top 20 for each query.
- User text cannot inject FTS5 syntax: each word is quoted and the words are OR'ed.
- **RRF is implemented here**: `score(d) = Σ 1 / (k + rank)` over all lists, rank from 1,
  `math.fsum` for order-independent sums, ties broken by id.
- The top 20 fused candidates are rescored by **bge-reranker-base** (fp32, 512-token limit for
  question plus receipt); the top 3 (`RAG_RERANK_TOP_N`) go to the LLM.
- Per-stage timings are returned with every result.

### Multi-query ([`multiquery.py`](src/invoice_rag/multiquery.py))
- When `RAG_MULTI_QUERY=true`, `qwen3:1.7b` writes N=3 paraphrases via a JSON schema.
- Duplicates are dropped, ignoring case and whitespace, including copies of the original question.
- Every query runs through dense search and BM25, and all lists are fused together.
- Filters always come from the original question.
- On any LLM or schema error, the original question is used alone.

### Grounded answering ([`answer.py`](src/invoice_rag/answer.py), [`llm.py`](src/invoice_rag/llm.py))
- The prompt shows the top 3 receipts, each labelled with its id. It tells the model to:
  - put only the final, concise answer in `answer`, never step-by-step reasoning (Qwen3 with
    thinking off sometimes writes its analysis there);
  - cite the ids it used;
  - copy amounts and dates exactly;
  - **never add up or average across receipts, and list each receipt's total instead**;
  - set `found=false` when the receipts don't answer the question.
- Ollama call: `/api/chat` with `format=<JSON schema>`, `think: false`, `temperature: 0`, a fixed
  `seed`, and `num_ctx: 8192`.
- **Validation:** the reply must parse into the Pydantic model `Answer{answer: str, citations:
  list[str], found: bool}`; extra keys are rejected.
- **Grounding check.** An answer is accepted only if:
  - every citation is a receipt that was shown;
  - a `found` answer cites at least one receipt;
  - every date in the answer equals the date of a cited receipt;
  - a date without a year ("April 14") matches a cited receipt's day and month;
  - every other number, including leading-dot amounts (`RM.99`), appears in a cited receipt's
    text, or in the user's question (an echoed "over RM 100" is the user's number, not a claim),
    or equals the number of cited receipts (so "you have 2 receipts" passes);
  - no amount is written in words ("nine hundred ringgit"): magnitude words (hundred, thousand,
    million, billion), or number words before "ringgit"/"sen", are a problem unless the word
    literally appears in a cited receipt or the question (some receipts print the amount in
    words);
  - only cited ids are blanked from the answer before numbers are checked, and only as whole
    tokens, so a receipt keyed like an amount (`RM9999`) cannot hide one.
- **Fallbacks:**
  - a failed check gets one retry, with the problems sent back to the model, and then becomes
    `could_not_verify`;
  - invalid JSON is handled the same way;
  - transport errors get one retry and then become `llm_error`;
  - an empty retrieval never calls the model.

## Measured performance

Hardware: Intel i7-9850H (6 cores / 12 threads, no AVX512-bf16), 30 GiB RAM, no GPU, Ubuntu,
Python 3.13.7, torch 2.15.0+cpu, Ollama 0.13.5.

| Operation | Measured |
|---|---|
| `load` (987 receipts) | 987 records, 247 high-value, 1 null total, 0 null dates |
| `index`, first run (247 receipts, 1024-token cap) | 413 s embedding, 7 min 03 s wall, 3.99 GB peak RSS |
| `index`, re-run with nothing changed | 0 embedded, sync 0.04 s, 5.3 s wall (model load) |
| `index` after editing one record | 1 re-embedded |
| `index` after changing the percentile 75 → 90 | 0 embedded, 148 vectors and 148 FTS rows deleted |
| Tokens per high-value receipt (Qwen3 tokenizer) | median 459, p95 748, max 954 |
| Query embedding | 127–176 ms |
| Filters / dense search / BM25 / fusion | 18–49 ms / 2.7–3.2 ms / 1.0–3.6 ms / < 0.4 ms |
| Rerank, 20 candidates | 5.28 s (3 / 5 / 13 candidates: 0.80 / 1.29 / 2.87 s) |
| `search` CLI end to end (incl. model loading) | 8.1–12.5 s wall, 4.0–4.6 GB peak RSS |

### Answer generation (qwen3:4b Q4_K_M on Ollama 0.13.5, CPU)

Ollama's own timings, with the model's prompt cache cleared before each run:

| Prompt | Prompt tokens | Prompt processing | Generation | LLM wall |
|---|---|---|---|---|
| 3 full receipts (filtered question) | 2,235 | 110.8 s (20.2 tok/s) | 148 tok, 22.7 s (6.5 tok/s) | 135.2 s |
| 3 receipts, header line only (experiment, not the default) | 445 | 18.8 s | 148 tok, 15.9 s | 36.4 s |
| same 3 full receipts on `qwen3:1.7b` (experiment) | 2,241 | 50.6 s (44.3 tok/s) | 70 tok, 5.4 s | 57.5 s |

End-to-end `invoice-rag ask` on the real index with the **current defaults**
(`RAG_RERANK_TOP_N=3`, `RAG_LLM_TIMEOUT_S=300`), Ollama prompt cache cleared before each question:

| Question | Status | Attempts | LLM time | Wall |
|---|---|---|---|---|
| "Which receipts from AEON were over RM 100?" | answered, 3 citations | 1 | 238.9 s | 249 s |
| "What was the total at BEYOND BROTHERS HARDWARE?" | answered, 3 citations | 1 | 158.6 s | 168 s |
| "How much did I spend on paint at a hardware store?" | not_found | 1 | 129.6 s | 143 s |

For comparison, the earlier default of 5 receipts (`RAG_RERANK_TOP_N=5`, timeout 900 s) measured
475.0 s (paint, not_found) and 708.3 s (AEON, 2 attempts, could_not_verify before the
question-number rule) of LLM time.

- Prompt processing at ~20 tokens/s dominates; model load is 1.2 s.
- Ollama runner memory with `num_ctx=8192` is 4.11 GB RSS; the `ask` process peaks at 3.99–4.27 GB.
- **On this CPU an answer takes about 2.5–4 minutes** with the defaults.

Retrieval-quality and answer-quality metrics are in [Evaluation](#evaluation).

## Evaluation

```bash
uv run python scripts/eval.py --out data/eval/run1            # golden set -> 6 systems -> reports
uv run python scripts/eval.py --out data/eval/run1 --resume   # continue after a crash
uv run python scripts/eval.py --out data/eval/run1 --report-only
```

One command builds the golden set, runs every system, and writes `report.md`, `results.json`
and `handcheck.md` into `--out`. It uses a fixed seed (`--seed`, default 0).
- **Crash-safe:** each finished question is appended (and fsync'd) to `<system>.jsonl`.
- **`--resume`** skips finished questions. It retries rows that ended in `llm_error`, and
  multi-query rows whose paraphrase call failed. It refuses if the golden set, seed, subset size
  or settings changed since the run began.

### Golden set (`src/invoice_rag/golden.py`)

154 questions, generated from SQLite with SQL ground truth (`relevant` = the high-value receipts
that answer the question):

| Stratum | Templates | Questions |
|---|---|---|
| answerable | A1 vendor total (30), A2 vendor + date (25, including 11 multi-receipt (vendor, date) groups), A3 date lookup (15), A4 exact amount (15), A5 item in the OCR text (12), A6 vendor + amount threshold (6) | 103 |
| unanswerable | U1 vendor with only below-threshold receipts (12), U2 invented vendor (8), U3 real vendor on a date without a receipt (6), U4 vendor + date with only below-threshold receipts (4) | 30 |
| vague | 21 hand-written questions with no vendor or date ("Did I buy any paint?", "What did I spend at restaurants?"), ground truth by a rule over vendor name, OCR text, date or total | 21 |

- **Relevance classes.** Relevance is counted by class, not by record. Identical receipts (same
  content hash, e.g. the SROIE pair `X51007103641` / `X51007103643`, which appears in U4-001)
  form one class. So do 6 receipts that were scanned twice: same bill number and timestamp,
  slightly different OCR (`NEAR_DUPLICATES`).
- **Multi-receipt groups.** A (vendor, date) group that is really one receipt scanned twice is
  labelled as such, not as a multi-receipt group.
- **Ambiguous vendors are left out of templates.** A template never names a vendor with several
  spellings, a vendor whose name contains another's, or a known alias (same GST number under two
  labels).
- **Templated questions have 1–3 relevant receipts,** so a top-3 answer can be complete.
- **Independent review before the run.** Three reviewers recomputed every ground truth from the
  raw data and read the receipts behind every vague rule; skeptics then checked their findings.
  26 confirmed issues were fixed in the data: item synonyms and plurals, rescans, a vendor alias,
  and 14 vague rules (Malay item names such as SIMEN for cement, dealer-run fuel stations,
  restaurants not named RESTORAN).

### Systems, scoring and the answer subset

- **Systems:** the full system and 5 ablations, each changing one thing: no reranker; dense
  only (no BM25); BM25 only (no dense); no metadata filters; multi-query on. Every system runs
  the production `Retriever` (via the `use_dense` / `use_bm25` / `use_filters` settings) and
  the production `answer_question`.
- **Retrieval metrics** cover all questions that have relevant receipts: recall@1/3/5/20,
  hit@3, MRR and nDCG@10 over the top 20 reranked candidates. A "ceiling" row shows a perfect
  ranking's score, because recall@k cannot reach 100 % when a question has more than k relevant
  receipts.
- **Answers:** the full system answers all 154 questions. Each ablation answers the same 30, a
  fixed-seed sample stratified by template.
- **"Correct" means:**
  - "how much" templates (A1, A2): answered, every expected total stated, every citation
    relevant;
  - "which receipt" templates (A3–A6): answered, citing exactly the relevant receipts;
  - unanswerable: refused (`not_found` or `could_not_verify`);
  - vague: answered, with every citation relevant.
- **Citation precision and recall** are averaged over answered questions only.
- **Hand check:** `handcheck.md` lists 20 full-system answers (12 answerable, 4 unanswerable, 4
  vague) with the cited receipts' text. Reviewer marks are read from `handcheck_marks.json`.

### Results (run `data/eval/run1`, 2026-12-01, seed 0)

The full run took 5 h 25 min on the test CPU: 924 work items, 0 LLM errors, no restarts. The
full reports are in `report.md` and `handcheck.md` in the run folder; the numbers below are
copied from them.

**Retrieval** (124 questions with relevant receipts, top 20 candidates):

| System | recall@1 | recall@3 | recall@20 | hit@3 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|
| full system | 71.5 | 81.9 | 94.5 | 94.3 | 0.905 | 0.885 |
| no reranker | **75.3** | **86.0** | 94.5 | **97.6** | **0.959** | **0.932** |
| dense only (no BM25) | 71.8 | 81.9 | 92.8 | 94.3 | 0.910 | 0.893 |
| BM25 only (no dense) | 71.2 | 80.8 | 89.9 | 90.3 | 0.872 | 0.856 |
| no metadata filters | 55.6 | 67.3 | 83.0 | 80.7 | 0.752 | 0.734 |
| multi-query on | 71.6 | 81.5 | 94.6 | 92.7 | 0.902 | 0.883 |
| *ceiling (perfect ranking)* | 78.3 | 90.9 | 98.4 | 100.0 | 1.000 | 1.000 |

**Answers, full system, all 154 questions:**

| Stratum | n | correct | answered | citation precision (answered) | could not verify |
|---|---|---|---|---|---|
| answerable | 103 | **89.3 %** | 97.1 % | 96.7 % | 0.0 % |
| unanswerable | 30 | **100 %** refused | 0.0 % | – | 0.0 % |
| vague | 21 | 61.9 % | 95.2 % | 74.2 % | 4.8 % |

Answer time per question: mean 52.0 s, median 35.3 s, p95 132.5 s.
- 73 % of unanswerable questions never reach the model: their filters leave nothing to
  retrieve.

**Ablations on the shared 30-question subset** (correct; mean answer time on the same
questions):

| System | correct | answerable | unanswerable | vague | mean answer time (s) |
|---|---|---|---|---|---|
| full system | 86.7 | 90.0 | 100.0 | 50.0 | 46.7 |
| no reranker | 86.7 | 90.0 | 100.0 | 50.0 | 44.9 |
| dense only | 86.7 | 90.0 | 100.0 | 50.0 | 47.6 |
| BM25 only | 83.3 | 90.0 | 100.0 | 25.0 | 47.3 |
| no metadata filters | 73.3 | 75.0 | 83.3 | 50.0 | 111.0 |
| multi-query on | 86.7 | 90.0 | 100.0 | 50.0 | 53.0 |

**What the numbers say:**
- **The metadata filters matter most.** Without them retrieval MRR falls from 0.905 to 0.752,
  one unanswerable question in six gets an answer, and answers take 2.4× as long.
- **The reranker hurts retrieval here.** Without it, every retrieval metric improves (MRR
  0.959 vs 0.905). On the failed item questions (A5), the reranker ranked the right receipt 6th,
  11th or 12th, outside the 3 shown to the model, while fused order ranked the same receipts 1st,
  3rd or 6th. Its 512-token limit truncating long receipts is the likely cause (not tested). On
  the 30-question answer subset the two score the same.
- **Hybrid search is better than BM25 alone,** mainly on vague questions (hit@3 66.7 % vs
  85.7 %). Dense alone is on par with hybrid here.
- **Multi-query adds nothing measurable** and costs about 6 s per question.
- **A model error, not a retrieval error:** A6-001 and A6-002 had exactly the right receipt,
  ranked 1st, yet qwen3:4b answered "no receipts were over RM 164". It mis-compared the amount
  on the receipt it was shown.

**Hand check (20 items):** I read every cited receipt; my marks are in `handcheck_marks.json`.
- **Agreed with the automatic score on 18 of 20.**
- **The 2 disagreements (A5-003, A5-004)** are answers citing a receipt that really lists the
  item, scored wrong only for not citing every matching receipt. The template says "Which
  receipt …" (singular), so I would accept them.
- **V-002 failed because of grounding.** The model's correct draft was rejected because its
  numbered list ("2.") contained a number that appears in no receipt: a grounding false
  positive.

**Known flaw in this run's golden set:** in A6-003, `KEDA PAPAN YEW CHJAN` is an OCR-typo label
of `KEDAI PAPAN YEW CHUAN`, and its RM 312.70 receipt also answers the question. The model
cited it correctly. Counted as relevant, the question has 4 receipts, more than top 3 can show,
so it stays incorrect either way. The golden set is left as it was run, for reproducibility.


## Testing

```bash
uv run pytest                      # unit tests (integration tests are skipped by default)
uv run pytest -m integration       # real models: embedder, reranker, Ollama (needs both pulled)
uv run pytest -m "" --cov=invoice_rag --cov-report=term-missing   # everything + coverage
uv run ruff check src tests scripts
uv run mypy                        # strict
```

- **Unit tests** use small deterministic stand-ins only where the component under test is *our*
  logic: a hash or bag-of-words embedder for index sync and fusion, a scripted LLM for
  validation and retries, and `httpx.MockTransport` for the HTTP contract of the LLM clients.
  They cover parsing, thresholds, incremental sync, filters, RRF, the FTS5 sanitiser, grounding,
  retries and fallbacks.
- **Hypothesis property tests:**
  - RRF output is the union of its inputs, its order is independent of list order, and an item
    ranked first everywhere comes first;
  - any text is a safe FTS5 query;
  - filter extraction never raises;
  - every number from a cited receipt passes grounding, and every other number fails.
- **Integration tests** (`-m integration`) use the real Qwen3 embedder, the real bge reranker and
  real Ollama models, with no mocks. They also run the CLI end to end on a small dataset.

Latest results (2026-12-01, after M6), from `scripts/check.sh --all`:

- ruff check and format clean; `mypy --strict` clean on 41 files.
- **530 passed, 11 xfailed** (541 collected: 510 unit, 31 integration with the real embedder,
  reranker and Ollama models), 4 min 42 s wall, **99.74 % line coverage**. The gate is 85 %; it
  is configured in `pyproject.toml` and shown to fail a run with 3 % coverage.
- M6 found 7 bugs in the source (grounding bypasses, lock handling, log leakage, a truncating
  download, a leaked connection). Each was pinned by a test, then fixed; `tests/README.md` lists
  them. Reverting any single fix on a scratch copy makes its test fail (12 of 12 checked).
- Every new M6 test was shown to kill a concrete mutant: the source change it guards against was
  applied to a scratch copy, and the test failed. Independent reviewers re-ran the key mutants.
- Prompt injection against the real model: receipts whose OCR text tells the model to inflate the
  total, cite a fake receipt, or pin a planted RM 4,321.00 on another receipt. In both questions
  tested, qwen3:4b reported the stored totals and cited only receipts it was shown. The test
  asserts the guarantees (no unshown citations, no number absent from the cited receipts,
  `sources` showing stored totals), not the model's wording.

## Known limitations

- **Embedded Qdrant is exact search, not HNSW** (see above). That's fine at this scale; a Qdrant
  server would be needed for HNSW.
- **Partial vendor names don't filter.** "Gardenia" doesn't match `GARDENIA BAKERIES`, so the
  question runs as plain hybrid search with no vendor filter. This will be measured on the M7
  golden set.
- **The reranker can hurt natural-language questions.** On "How much did I spend on paint at a
  hardware store?", all 6 paint receipts were in the fused top 20, but the reranker moved them
  all out of the top 5. Its 512-token limit truncates long receipts that the 1024-token embedder
  and BM25 saw in full. This is one observation; the M7 with/without-reranker ablation will
  measure it.
- **Answer latency on CPU.** Prompt processing runs at ~20 tokens/s with qwen3:4b, so an answer
  takes about 2.5–4 minutes with 3 receipts (measured above), and 8–12 minutes with 5.
- **Only 3 receipts reach the model.** A question matching more receipts (5 AEON receipts are
  over RM 100) gets an answer about the top 3 only. Raise `RAG_RERANK_TOP_N` (and the timeout)
  to trade latency for completeness.
- **Answer style.** The model sometimes copies the prompt's `[receipt id=…]` labels into the
  answer text. This is harmless for grounding, since record ids are ignored by the check, but
  untidy.
- **Sums across receipts fail grounding by design.** A total over several receipts appears in no
  single receipt. The prompt asks the model to list each total instead; a computed sum ends as
  `could_not_verify`.
- **Answers copying an uncited receipt's label fail verification.** Since the M6 fix, only
  cited receipt ids are blanked out of an answer before its numbers are checked. A copied
  `[receipt id=…]` label of a receipt the answer does not cite has its digits checked, so the
  answer ends as `could_not_verify`.
- **The reranker lowers retrieval quality on this data** (see [Evaluation](#evaluation)).
  It is still on by default, pending a decision.
- **Numbered lists can fail grounding.** A list marker such as "2." is checked like an amount,
  so a correct answer formatted as a numbered list can end as `could_not_verify`.
- **No aggregates or relative dates.** "My most expensive receipt" and "late 2017" are not
  understood: there is no filter or calculation for them.
- **The answer model can mis-compare amounts** ("over RM 164" with a receipt for 179.50 shown).
- **Grounding is lexical.** It checks that numbers and dates exist in cited receipts, not that
  they are attributed to the right field, e.g. a line-item price presented as the total.
- **Single process, one request at a time.** Embedded Qdrant holds a file lock, so only one
  process can use `data/qdrant`. The API runs every query and ingest on one worker thread; with
  CPU answer times of minutes, queued requests wait that long.
- **Docker is unverified** (see [Docker](#docker-not-verified)), and it needs the host's Ollama to
  listen on an address containers can reach.
- **No cancellation.** A `/query` whose client has disconnected still runs to completion on the
  worker, delaying the requests queued behind it.
- **Vendor names are trusted.** Vendor matching uses every stored vendor name. A receipt
  ingested with a vendor named like a common word (e.g. `WHAT`) would turn questions containing
  that word into a filter on that vendor.
- **Upstream warnings.** qdrant-client 1.20.0 leaks a SQLite `:memory:` connection
  (`persistence.py:53`) and, when a second client is refused, the `.lock` file handle and the
  collection's storage connection (`persistence.py:67`). They show as `ResourceWarning` in
  tests; a tracer confirmed every unclosed connection was opened inside qdrant-client, none by
  this project's code.

## Project layout

```
scripts/download_data.py     fetch SROIE (pinned revision), keep labels + OCR, delete images
scripts/eval.py              run the evaluation (resumable), write report.md / handcheck.md
scripts/check.sh             all quality gates in one command
src/invoice_rag/
  config.py                  all settings (pydantic-settings, RAG_ env prefix, .env)
  parsing.py                 totals, dates (day-first rules), OCR cleaning
  records.py                 Record model, serialisation, content hash
  store.py                   SQLite schema, upsert, percentile threshold, high-value flag
  embed.py                   Qwen3 embedder (fp32, query prompt, normalised)
  index.py                   embedded Qdrant + FTS5, incremental sync
  filters.py                 deterministic vendor / date / amount filters
  retrieve.py                dense, BM25, RRF, reranker, Retriever, version check
  multiquery.py              paraphrase expansion
  llm.py                     Ollama and OpenAI-compatible JSON chat clients
  answer.py                  prompt, schema validation, grounding check, retry, fallbacks
  pipeline.py                shared orchestration for CLI and API: load, index, ingest, search, ask, health
  api.py                     FastAPI app: /query /ingest /health /metrics, lifespan, single worker thread
  logs.py                    JSON logging; request id from a ContextVar
  golden.py                  golden question set with SQL ground truth
  evaluate.py                evaluation: metrics, ablations, checkpoints, reports
  metrics.py                 Prometheus metrics (per-app registry)
  cli.py                     invoice-rag load | index | search | ask
Dockerfile, docker-compose.yml   API image + Compose service using the host's Ollama (not verified)
tests/unit/                  fast tests, no model downloads
tests/integration/           real models (pytest -m integration)
```

## Licences and attribution

- **Code:** MIT, see [LICENSE](LICENSE).
- **Data:** SROIE, from the ICDAR 2019 Robust Reading Competition "Scanned Receipt OCR and
  Information Extraction" (Huang et al., ICDAR 2019). Obtained from the Hugging Face mirror
  `jsdnrs/ICDAR2019-SROIE` under **CC-BY-4.0** as stated by the mirror. Not redistributed here.
- **Models**, all downloaded at run time and not redistributed:
  - Qwen3-Embedding-0.6B: Apache-2.0
  - bge-reranker-base: MIT
  - Qwen3 4B / 1.7B: Apache-2.0
