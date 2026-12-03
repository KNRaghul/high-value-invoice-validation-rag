# Verification

This file maps the claims in [README.md](README.md) to the command that proves each one and that
command's real output. The output is quoted here because the logs live under `data/`, which is
git-ignored. Every quoted line was copied from a file or a terminal, not retyped from memory.

- **Clean-room run, 2026-12-03.** Most evidence comes from it. The working tree's 55 files were
  copied to `data/cleanroom` (git-ignored) without `.venv`, `data/` or caches, and set up from
  scratch following the README. Logs are in `data/cleanroom-logs/`.
- **What it reused** (as decided for M8): the local Hugging Face model cache and the Ollama
  models. Everything else was rebuilt, including a fresh SROIE download.
- **Two scripts were added later.** `scripts/verify_claims.py` and `scripts/bench.py` were
  written during the clean-room run and copied in after the initial copy. They only read data
  and measure; they change nothing.
- **Tests that prove a claim** are named as `file::test`. All of them pass in the final
  working-tree run ([§9](#9-tests)) and in the clean room (611 passed).

Hardware for every measurement: Intel i7-9850H, 6 cores / 12 threads, 30 GiB RAM, no GPU,
Ubuntu 26.04.1 LTS, Python 3.13.7, torch 2.15.0+cpu, Ollama 0.13.5. It was measured with
nothing else running, except where a row says otherwise.

```text
$ lscpu | grep -E 'Model name|Thread|^CPU\(s\)'; grep -c avx512_bf16 /proc/cpuinfo; free -g
CPU(s):                                  12
Model name:                              Intel(R) Core(TM) i7-9850H CPU @ 2.60GHz
Thread(s) per core:                      2
0
Mem:              30 ...
$ ollama --version
ollama version is 0.13.5
```

---

## 1. Clean-room procedure

| Step | Command (in `data/cleanroom`) | Output (log) |
|---|---|---|
| Copy | `rsync -a --exclude '.venv/' --exclude '/data/' --exclude '.git/' --exclude '__pycache__/' --exclude '.mypy_cache/' --exclude '.pytest_cache/' --exclude '.ruff_cache/' --exclude '.hypothesis/' --exclude '.coverage' ./ data/cleanroom/`, then a sha256 comparison with `git ls-files -co --exclude-standard` (minus `data/`) | `cleanroom is git-ignored` · `clean-room files == working tree files (55)`; started `2026-12-03T06:37:40Z` (`started.txt`) |
| Environment | `uv sync` | `Using CPython 3.13.7` · `Creating virtual environment at: .venv` · `Resolved 81 packages` · `wall 178.35s` (`01_uv_sync.log`) |
| Data | `uv run python scripts/download_data.py` | see [§2](#2-data) (`02_download.log`) |
| Load | `uv run invoice-rag load` | see [§2](#2-data) (`03_load.log`) |
| Index | `uv run invoice-rag index` | see [§6](#6-pipeline-details-and-measured-performance) (`04_index.log`) |
| Gates | `scripts/check.sh --all` | `All checks passed!` · `46 files already formatted` · `Success: no issues found in 45 source files` · `Total coverage: 98.90%` · `611 passed, 3 warnings in 303.43s` · `wall 341.88s` (`05_check_all.log`) |
| API | uvicorn, `/health`, `/query`, a `422`, `/metrics`, SIGTERM | see [§4](#4-http-api) (`api/`) |
| Evaluation | `uv run python scripts/eval.py --out data/eval/run2` | see [§8](#8-evaluation) (`06_eval.log`, `data/cleanroom/data/eval/run2/`) |
| Data claims | `uv run python scripts/verify_claims.py --tokens` | see [§2](#2-data) (`07_verify_claims.json`) |
| Environment facts | `ollama --version`, `ollama list`, `ollama show`, Hub licence API, `du -sh`, `lscpu`, `curl https://rrc.cvc.uab.es/`, `docker info` | `08_env.txt` |
| Incremental sync | `index` re-run, one edited record, percentile 75 → 90, on copies of the clean-room data | `09_incremental.txt` |
| Benchmarks | `scripts/bench.py dtype`, `scripts/bench.py llm`, `search` with and without the reranker, `ollama ps` | `10_…` to `13_…` |

The 3 warnings in the test runs are qdrant-client's own `ResourceWarning`s ([§10](#10-known-limitations)).

---

## 2. Data

```text
$ uv run python scripts/download_data.py                         # 02_download.log
train: data/train-00000-of-00001.parquet read (318.6 MB parquet)
test: data/test-00000-of-00001.parquet read (191.0 MB parquet)
wrote 987 records to data/raw/sroie.jsonl (1.01 MB), sha256=fdfe8242631c0c4592b41acc753fd27fe9c390124e1e5bed5623507b7cd79a1e
temporary parquet folder removed: True
wall 223.86s

$ uv run invoice-rag load                                        # 03_load.log
{... "msg": "date '12/28/2017' is impossible day-first; read month-first as 2017-12-28"}
{... "msg": "date '12/13/2016' is impossible day-first; read month-first as 2016-12-13"}
{... "msg": "date '4/22/2018' is impossible day-first; read month-first as 2018-04-22"}
{"records": 987, "high_value": 247, "percentile": 75.0, "threshold": 63.5375, "null_total": 1, "null_date": 0, "db": "data/invoices.db"}
wall 1.39s peakRSS 108420KB

$ uv run python scripts/verify_claims.py --tokens                # 07_verify_claims.json
{"raw_jsonl_sha256": "fdfe8242631c0c4592b41acc753fd27fe9c390124e1e5bed5623507b7cd79a1e",
 "raw_jsonl_mb": 1.01, "records": 987, "splits": {"train": 626, "test": 361},
 "null_totals": 1, "negative_totals": 3, "null_dates": 0,
 "month_first_warnings": 3, "unparseable_date_warnings": 0,
 "threshold": 63.5375, "high_value": 247, "high_value_distinct_vendors": 134,
 "threshold_excluding_negatives": 63.7, "high_value_excluding_negatives": 246,
 "identical_receipt_groups": [["X51007103641", "X51007103643"]],
 "max_words_per_row": 153, "max_word_chars": 69, "max_ocr_chars_per_row": 1228, "max_row_bytes": 1989,
 "tokenizer": "Qwen/Qwen3-Embedding-0.6B@97b0c614", "high_value_receipts": 247,
 "tokens_median": 459, "tokens_p95": 748, "tokens_max": 954, "over_512": 86, "over_1024": 0}
```

| README claim | Evidence |
|---|---|
| 987 receipts (626 train + 361 test) | `records`, `splits` above |
| Mirror pinned to revision `bffe40c2…`, CC-BY-4.0 | `src/invoice_rag/config.py:24` `dataset_revision: str = "bffe40c26759f3376ec2b3ae9031dbba54cd587c"`, passed to `hf_hub_download(revision=…)` in `scripts/download_data.py`; Hub API `jsdnrs/ICDAR2019-SROIE license: ['cc-by-4.0']` (`08_env.txt`) |
| RRC site fails TLS verification (re-checked 2026-12-03) | `curl: (60) SSL certificate OpenSSL verify result: unable to get local issuer certificate (20)` · `curl exit=60` (`08_env.txt`) |
| 510 MB of parquet, JSONL 1.01 MB, sha256 `fdfe8242…`, temp folder deleted | download log above: 318.6 + 191.0 MB. The sha256 is identical to the one recorded in M0 |
| The dataset is never committed; `data/` is git-ignored | `git check-ignore -v data/raw/sroie.jsonl` → `.gitignore:226:data/	data/raw/sroie.jsonl`; `git ls-files data \| wc -l` → `0` |
| All 987 ids kept, including two byte-identical receipts | `identical_receipt_groups` above; `tests/unit/test_evaluate.py::test_identical_receipts_share_a_class` |
| Month-first fallback for 3 receipts, 0 unparseable dates | the 3 warnings in the load log; `month_first_warnings: 3`, `unparseable_date_warnings: 0`; `tests/unit/test_parsing.py::test_month_first_fallback_is_logged`, `::test_unparseable_date_is_none_with_warning`, `::test_eight_digits_starting_20_but_invalid_falls_back_to_ddmmyyyy`, `::test_parse_date` |
| 3 negative totals kept, 1 null total | `negative_totals: 3`, `null_totals: 1`; `tests/unit/test_parsing.py::test_parse_total`, `::test_empty_total_is_none_without_warning` |
| `currency` MYR, `line_items` `[]`, OCR text cleaned and stored | `tests/unit/test_records_store.py::test_from_raw_normalises_fields`, `tests/unit/test_parsing.py::test_clean_ocr` |
| The serialised header + OCR body format | `tests/unit/test_records_store.py::test_serialise_exact_text` |
| Threshold = linear-interpolation percentile of non-null totals | `tests/unit/test_records_store.py::test_compute_threshold`, `tests/unit/test_properties.py` (threshold equals the inclusive percentile) |
| At P75: MYR 63.5375, 247 of 987 high-value, 134 distinct vendors | `threshold`, `high_value`, `high_value_distinct_vendors` |
| Excluding negatives: threshold 63.70, one receipt fewer | `threshold_excluding_negatives: 63.7`, `high_value_excluding_negatives: 246` |
| Only the 247 records reach the indexes, reranker and LLM | `tests/unit/test_index.py::test_sync_indexes_only_high_value`, `::test_low_value_record_is_never_indexed`, `tests/unit/test_records_store.py::test_only_high_value_records_are_returned` |
| Real SROIE rows: ≤ 153 words, ≤ 1,228 characters | `max_words_per_row: 153`, `max_ocr_chars_per_row: 1228` |
| Longest high-value receipt 954 tokens; median 459, p95 748; 86 over 512, none over 1024 | `tokens_*`, `over_512`, `over_1024` above; `tests/integration/test_embed_index.py::test_longest_receipt_fits_under_cap` |

---

## 3. Quick start, CLI and disk

| README claim | Evidence |
|---|---|
| The Quick start works as written | it was followed in the clean room: §1 steps `uv sync` → download → `load` → `index`; `ask` is exercised by `tests/integration/test_cli.py::test_ask_command` and the API transcript in §4 |
| Python environment 1.5 GB, embedder 1.2 GB, reranker 1.1 GB | `du -sh`: `1.5G data/cleanroom/.venv`, `1.2G …/models--Qwen--Qwen3-Embedding-0.6B`, `1.1G …/models--BAAI--bge-reranker-base` (`08_env.txt`) |
| Ollama models 2.5 GB and 1.4 GB, qwen3:4b is Q4_K_M | `ollama list`: `qwen3:1.7b 8f68893c685c 1.4 GB`, `qwen3:4b 359d7dd4bcda 2.5 GB`; `ollama show qwen3:4b`: `quantization Q4_K_M` (`08_env.txt`) |
| The reranker is only downloaded/loaded if turned on | `tests/unit/test_pipeline.py::test_reranker_is_off_by_default_and_not_even_loaded`; `tests/integration/test_api_models.py::test_in_process_with_real_models` (no `rerank` timing or metric) |
| `HF_HUB_OFFLINE=1` runs fully offline | the clean room's API run, evaluation (`HF_HUB_OFFLINE=1 nohup uv run python scripts/eval.py --out data/eval/run2`), incremental runs and benchmarks all set it and loaded the models from the cache; the integration tests set it too (`tests/integration/test_api_models.py::env_for`) |
| `load` / `index` / `search` / `ask` behave as the table says | `tests/unit/test_records_store.py::test_cli_load`, `tests/integration/test_cli.py::test_load_index_search`, `::test_ask_command` |
| The four statuses and their `found` / `citations` | `tests/unit/test_answer.py::test_grounded_first_attempt`, `::test_model_says_not_found`, `::test_empty_retrieval_never_calls_the_model`, `::test_two_failures_give_could_not_verify`, `::test_llm_error_twice` |
| Results as JSON on stdout, logs as JSON lines on stderr | `tests/integration/test_cli.py` parses stdout as JSON; `tests/unit/test_logs.py::test_handler_writes_json_to_current_stderr` |

---

## 4. HTTP API

The README's transcript is the clean room's real output (`data/cleanroom-logs/api/`).
Settings were the defaults, with `HF_HUB_OFFLINE=1`. The Ollama model was unloaded first
(`curl -s localhost:11434/api/generate -d '{"model":"qwen3:4b","keep_alive":0}'`). Then
`.venv/bin/uvicorn --factory invoice_rag.api:create_app --host 127.0.0.1 --port 8766 --workers 1`
was started, the four requests were sent with `curl`, and the server was stopped with
`kill -TERM`.

```text
$ cat api/health.json
{"status":"ok","records":987,"high_value":247,"indexed":247,"threshold":63.5375,"index_ready":true,"llm":{"backend":"ollama","reachable":true,"models_missing":[],"error":null}}
$ cat api/query.json
{"request_id":"readme-demo-2","status":"answered","answer":"The total at BEYOND BROTHERS HARDWARE was MYR 63.60 on 2018-02-05, MYR 67.85 on 2017-11-10, and MYR 599.45 on 2018-03-14.","citations":["X51005677339","X51005675914","X51005663297"],"found":true,"sources":[...],"attempts":1,"timings_ms":{"filters":35.93,"embed":137.06,"dense":2.51,"bm25":4.33,"fuse":0.14,"multi_query":0.0,"retrieve":179.97,"llm":144526.43}}
$ cat api/query422.txt
{"detail":[{"type":"string_too_short","loc":["body","question"],"msg":"String should have at least 1 character"}],"request_id":"c8a16bb59040439190a7e5659def1f9d"}
HTTP 422
$ cat api/summary.txt
startup_s 6.622235400
query wall 144.71s
server exit 143
$ grep ^process_resident_memory_bytes api/metrics.txt
process_resident_memory_bytes 3.047006208e+09
$ python3 -c "...json.loads(line) for every line of api/server.err..."
lines 21 json 21
['Waiting for application shutdown.', 'shutdown complete: Qdrant and SQLite closed', 'Application shutdown complete.']
```

`server exit 143` is the shell's code for a process ended by SIGTERM (128 + 15).
`tests/integration/test_api_models.py::test_real_uvicorn_server_shuts_down_gracefully`
documents why: uvicorn shuts down gracefully, then re-raises the signal.

| README claim | Evidence |
|---|---|
| Request/response shapes, field limits, unknown fields rejected | `tests/unit/test_api_contract.py` (14 tests: OpenAPI paths, schemas, JSON types), `tests/unit/test_api.py::test_query_rejects_invalid_input`, `::test_query_accepts_max_length_and_not_json`, `::test_ingest_rejects_invalid_rows`, `::test_ingest_accepts_rows_at_the_limits` |
| Body ≤ 8 MiB, `413` above | `tests/unit/test_api.py::test_body_over_the_limit_is_413` |
| `422` when no record would have a total; nothing written | `tests/unit/test_api.py::test_ingest_without_any_total_is_rejected_and_writes_nothing`, `::test_rows_without_totals_are_fine_when_the_store_has_totals` |
| One worker thread; requests queue | `tests/unit/test_api.py::test_queries_queue_on_one_worker_thread` |
| `/health` and `/metrics` never wait; 3 s LLM probe | `tests/unit/test_api.py::test_health_ok`, `::test_health_llm_states`; `tests/unit/test_pipeline.py::test_health`; the probe timeout is `src/invoice_rag/llm.py:20` `HEALTH_TIMEOUT_S = 3.0` |
| Validation errors never echo input | `tests/unit/test_api.py::test_validation_errors_never_echo_input`; the `422` above |
| `/ingest` is not atomic; `/health` degraded until a later sync; threshold can move | `tests/unit/test_api.py::test_failed_ingest_leaves_health_degraded`, `::test_ingest_update_moves_threshold`, `::test_reopen_failure_is_reported_then_self_heals`, `tests/unit/test_failures.py::test_lock_during_ingest_reopen_self_heals` |
| Newly ingested vendors filter immediately | `tests/unit/test_api.py::test_ingest_adds_searchable_records` |
| Health `ok` only when indexed, LLM up, answer model present; a missing rewrite model only disables multi-query | `tests/unit/test_api.py::test_health_degraded_when_index_is_stale`, `tests/unit/test_pipeline.py::test_llm_status_model_matching`, `::test_llm_status_accepts_implicit_latest_tag` |
| Shutdown closes Qdrant (lock released) and SQLite | `tests/unit/test_api.py::test_shutdown_closes_qdrant_sqlite_and_llm`; the real-server test and the clean room's `shutdown complete` line |
| Request ids kept if valid, else replaced | `tests/unit/test_api.py::test_request_id_header` |
| JSON logs incl. uvicorn's; question only at DEBUG | `tests/unit/test_api.py::test_logs_carry_request_id_and_hide_question_at_info`, `::test_question_is_logged_at_debug`, `::test_failed_rewrite_does_not_log_the_question`; `lines 21 json 21` above |
| The metric names listed | `tests/unit/test_api.py::test_metrics`, `::test_unknown_http_methods_share_one_metric_label`; `tests/unit/test_api_contract.py` parses the exposition with `prometheus_client.parser` |
| Startup 6.6 s, query 144.7 s, 3.05 GB RSS, 21 JSON stderr lines | `api/summary.txt`, `api/metrics.txt`, `api/server.err` above |

---

## 5. Docker (not verified), configuration, backends

| README claim | Evidence |
|---|---|
| Dockerfile / Compose never built or run; only `docker compose config` | `08_env.txt`: `failed to connect to the docker API at unix:///home/whirldata/.docker/desktop/docker.sock …` and `docker compose config: parses OK` |
| Every setting has an `RAG_` override, `.env` works, bad values rejected | `tests/unit/test_config.py::test_defaults`, `::test_env_overrides`, `::test_env_file`, `::test_invalid_values_rejected` |
| Defaults in the table (incl. `RAG_USE_RERANKER=false`, `RAG_ANSWER_AMOUNT_NOTE=true`) | `tests/unit/test_config.py::test_defaults`; `src/invoice_rag/config.py` |
| Dense and BM25 cannot both be off | `tests/unit/test_retrieve.py::test_at_least_one_retriever_is_required` |
| `RAG_EMBED_BATCH_SIZE=1` fastest on the test CPU | M2 measurement (16 receipts, 512-token cap; not re-run): `batch=1: 20.55s -> 0.78 docs/s`, `batch=2: 23.55s -> 0.68 docs/s`, `batch=4: 27.35s -> 0.58 docs/s` |
| ~460 prompt tokens per receipt (median), ~18 tokens/s | `tokens_median: 459` (§2, counted with the Qwen3 embedder's tokenizer); `prompt_tokens_per_s: 17.9` (§7) |
| 3 long receipts measured 160 s (cold start) | `wall_s: 159.5` (§7) |
| The OpenAI-compatible client is tested against Ollama's `/v1`; not run against vLLM | `tests/integration/test_answer_models.py::test_openai_compatible_backend`; `tests/unit/test_llm.py::test_openai_request_and_reply`. No vLLM run exists |

---

## 6. Pipeline details and measured performance

### Embeddings, indexes, sync

| README claim | Evidence |
|---|---|
| fp32; bf16 4.8× slower, cosine ≥ 0.998 (16 receipts, 1024 cap) | `scripts/bench.py dtype` (`10_bench_dtype.txt`): `"float32": {"seconds": 28.3, "docs_per_s": 0.566}`, `"bfloat16": {"seconds": 134.7, "docs_per_s": 0.119}`, `"bf16_slowdown": 4.76`, `"cosine_min": 0.9983`. The CPU has no `avx512_bf16` (count 0, above) |
| Query prompt only for queries; vectors L2-normalised | `tests/integration/test_embed_index.py::test_query_gets_prompt_documents_do_not`, `::test_vectors_are_normalised`, `::test_model_identity` |
| Input capped at the token limit | `tests/integration/test_embed_index.py::test_input_is_capped_at_max_seq_length` |
| Model, revision and cap in every payload; mismatch refused | `tests/unit/test_index.py::test_payload_carries_model_and_version`, `tests/unit/test_retrieve.py::test_version_check`, `::test_retriever_rejects_mismatched_embedder`, `tests/unit/test_api.py::test_startup_refuses_mismatched_embedder` |
| Point id = `uuid5(SROIE id)`; one process per folder; lock always released | `tests/unit/test_index.py::test_point_id_is_deterministic_uuid`, `::test_open_qdrant_twice_is_refused`, `::test_lock_is_released_after_sync` |
| Embedded Qdrant is exact search; the HNSW block is a placeholder | qdrant-client 1.20.0 source in the clean room's `.venv`: `qdrant_client/local/local_collection.py:757` `scores = calculate_distance(query_vector, vectors, distance)` scores every stored vector; `:3608-3611` returns a fixed `hnsw_config=models.HnswConfig(m=16, ef_construct=100, full_scan_threshold=10000)` |
| Incremental sync: only new/changed embedded; no longer high-value deleted; percentile or cap change re-indexes what is needed | `tests/unit/test_index.py::test_second_sync_embeds_nothing`, `::test_changed_record_reembeds_exactly_one`, `::test_percentile_change_adds_and_removes`, `::test_new_embedding_revision_reembeds_everything`, `::test_new_token_cap_reembeds_everything`, and the real-model runs below |

### Measured performance table

| README row | Output |
|---|---|
| `uv sync` 178 s | `wall 178.35s`; `Using CPython 3.13.7`; `data/cleanroom/.venv/bin/python -c 'import torch; print(torch.__version__)'` → `2.15.0+cpu` |
| download 510 MB in 224 s, sha256 identical | §2 |
| `load` 987 / 247 / 1 null total / 0 null dates / 1.4 s | §2 |
| `index` first run: 391 s embedding, 441 s wall, 4.02 GB peak RSS | `04_index.log`: `{"high_value": 247, "embedded": 247, "vectors_deleted": 0, "fts_upserted": 247, "fts_deleted": 0, "embed_seconds": 391.399, "total_seconds": 430.49, …}` · `wall 440.69s peakRSS 4017308KB` |
| re-run with nothing changed: 0 embedded, sync 0.05 s, 6.7 s wall | `12_search_index.txt`, after the evaluation: `{"high_value": 247, "embedded": 0, …, "total_seconds": 0.05, …}` · `wall 6.67s peakRSS 3991876KB`. (An earlier re-run on a copy, while the evaluation was using the CPU, took `wall 11.64s`, `total_seconds 0.078`: `09_incremental.txt`) |
| after editing one record: 1 re-embedded | run on copies of the clean-room `invoices.db` and `qdrant/` (`data/cleanroom-logs/incr`, `incr2`) with `HF_HUB_OFFLINE=1`; `09_incremental.txt`: `edited X51005663297` · `{"high_value": 247, "embedded": 1, "vectors_deleted": 0, "fts_upserted": 1, …}` |
| percentile 75 → 90: threshold 141.075, 99 high-value, 0 embedded, 148 + 148 deleted | `09_incremental.txt`, fresh copy: `{"records": 987, "high_value": 99, "percentile": 90.0, "threshold": 141.075, …}` · `{"high_value": 99, "embedded": 0, "vectors_deleted": 148, "fts_upserted": 0, "fts_deleted": 148, …}`. (On the copy where one record had been edited, the edit was undone by `load` and that record re-embedded: `"embedded": 1`) |
| rebuilt index identical to the M3 one | `.venv/bin/python data/m8-logs/compare_index.py data data/cleanroom/data` (script quoted in [§13](#13-the-index-comparison-script); it scrolls every Qdrant point with its vector and payload, and reads the FTS, records and meta tables; output in `data/m8-logs/14_index_compare.txt`): `points: 247 247 same ids: True` · `max \|vector difference\|: 0.0` · `payloads identical: True` · `FTS rows: 247 identical: True` · `records: 987 identical: True` · `meta identical: True`. The working tree's index was built in M3; its collection was last written `2026-12-01 10:04` |
| tokens per receipt | §2 |
| float32 vs bfloat16 | above |
| per-stage means over 158 questions | `results.json` → `systems.full.latency_s.stage_ms_mean`: `{"bm25": 0.6875, "dense": 2.4668, "embed": 188.7962, "filters": 61.2951, "fuse": 0.189, "llm": 57245.7795, "multi_query": 0.0, "retrieve": 225.465}` |
| reranking mean 2.4 s per question; 6.8 s for 20 candidates | `report.md` latency table: `with reranker | 52.8 | 139.1 | 2.4 | 2,418 | 61,325`; `12_search_index.txt` (unfiltered question, 20 candidates): `'rerank': 6769.54` |
| `search` CLI 7.2 s / 3.99 GB; with reranker 15.4 s / 4.36 GB | `12_search_index.txt`: `wall 7.19s peakRSS 3992136KB`; `wall 15.42s peakRSS 4364892KB` |

The search question in `12_search_index.txt` was `"How much did I spend on paint at a hardware
store?"`. It names no vendor, date or amount, so no filter applies and all 247 receipts are
candidates. Both searches and the `index` re-run used `HF_HUB_OFFLINE=1`, after the evaluation
had finished.

### Filters, retrieval, multi-query, grounding

| README claim | Evidence |
|---|---|
| Vendor normalisation (`MR. D. I. Y. (KUCHAI) SDN BHD` → `MR DIY`), whole-word, squashed and fuzzy matching; generic names never matched; variants OR'ed; all 987 records | `tests/unit/test_filters.py::test_normalise_vendor`, `::test_vendor_match`, `::test_vendor_no_match`, `::test_short_keys_need_exact_match`, `::test_below_threshold_vendor_gives_empty_list`; vendor properties in `tests/unit/test_properties.py` |
| Date forms (day, month, year, spans) | `tests/unit/test_filters.py::test_dates`; every month spelling and span order in `tests/unit/test_properties.py` |
| Amount comparators, inclusive `between`, ±0.005 exact, dates never read as amounts | `tests/unit/test_filters.py::test_amounts`, `::test_over_amount_roundtrip`, `::test_combined_filters`; every comparator phrase against SQLite in `tests/unit/test_properties.py` |
| Filter extraction never raises | `tests/unit/test_filters.py::test_extract_never_raises` (Hypothesis) |
| One parameterised SQL; ids restrict Qdrant and FTS5; empty → nothing, filter never dropped | `tests/unit/test_filters.py::test_allowed_ids`, `::test_allowed_ids_rejects_bad_operator`, `tests/unit/test_retrieve.py::test_dense_search_respects_allowed`, `::test_bm25_ranks_and_filters`, `::test_filter_matching_nothing_returns_empty`, `tests/integration/test_retrieve_models.py::test_below_threshold_vendor_returns_nothing` |
| User text cannot inject FTS5 syntax | `tests/unit/test_retrieve.py::test_fts_query`, `::test_any_text_is_a_valid_fts_query` (Hypothesis) |
| RRF formula, `fsum`, ties by id | `tests/unit/test_retrieve.py::test_rrf_hand_computed`, `::test_rrf_small_k_and_ties`, `::test_rrf_counts_a_duplicate_once_per_list`, `::test_rrf_output_is_the_union_without_duplicates`, `::test_rrf_ignores_list_order`, `::test_rrf_first_everywhere_is_first` |
| Top 3 to the LLM; reranker reorders 20 and cuts to top 3 when on | `tests/unit/test_retrieve.py::test_rerank_reorders_and_cuts_to_top_n`, `::test_rerank_candidates_limit`; `tests/integration/test_retrieve_models.py::test_reranker_identity`, `::test_reranker_prefers_the_relevant_document` |
| Reranker worse on this data: M7 MRR 0.959 vs 0.905, recall@20 equal; M8 0.947 vs 0.892 | M7, `data/eval/run1/report.md` (the full system then had the reranker on): `full system \| 124 \| 71.5 \| 81.9 \| 84.2 \| 94.5 \| 94.3 \| 0.905 \| 0.885` · `no reranker \| 124 \| 75.3 \| 86.0 \| 88.2 \| 94.5 \| 97.6 \| 0.959 \| 0.932`. M8: [§8](#8-evaluation) |
| Per-stage timings with every result | `tests/integration/test_retrieve_models.py::test_stage_timings_are_recorded`; `timings_ms` in §4 |
| Multi-query: 3 paraphrases, de-duplicated, fused; filters from the original; errors fall back | `tests/unit/test_multiquery.py::test_request`, `::test_dedupe_and_limit`, `::test_failures_fall_back_to_no_paraphrases`; `tests/unit/test_retrieve.py::test_extra_queries_are_fused`; `tests/unit/test_answer.py::test_multi_query_paraphrases_reach_the_retriever`, `::test_multi_query_off_by_default`; `tests/integration/test_answer_models.py::test_multi_query_with_real_rewriter` |
| Prompt rules (no reasoning in `answer`, list totals, never sum) | `tests/unit/test_answer.py::test_prompt_forbids_reasoning_in_the_answer`, `::test_listing_totals_instead_of_summing_passes`; `tests/integration/test_answer_models.py::test_multi_receipt_answer_lists_totals` |
| Amount note only when an amount filter chose the receipts | `tests/unit/test_answer.py::test_amount_note_wording`, `::test_amount_note_only_when_an_amount_filter_was_applied` |
| Amount note added because M7 twice answered "none" (RM 164, RM 367) with the receipt ranked first | `data/eval/run1/full.jsonl`: `A6-001` "Which One One Three Seafood Restaurant receipts were over RM 164?", ranking `['X51008164999', …]` (total 179.5), draft `"No receipts were found that were over RM 164."`; `A6-002` "… Syarikat Perniagaan Gin Kee receipts were over RM 367?", ranking `['X51005663324', …]`, draft `"No receipts from Syarikat Perniagaan Gin Kee were over RM 367."` |
| Ollama call options (`format`, `think: false`, temperature 0, seed, `num_ctx`) | `tests/unit/test_llm.py::test_ollama_request_and_reply`; `tests/integration/test_answer_models.py::test_answer_is_deterministic` |
| Pydantic validation, extra keys rejected | `tests/unit/test_answer.py::test_invalid_json_is_retried`, `::test_schema_violation_twice` |
| Grounding: shown citations only; `found` needs a citation; dates; yearless dates; numbers, leading-dot amounts; question numbers; count of cited receipts; amount words; cited ids blanked as whole tokens | `tests/unit/test_answer.py::test_grounded_answers_pass`, `::test_ungrounded_answers_fail`, `::test_any_number_from_the_cited_receipt_passes`, `::test_numbers_not_in_the_receipt_fail`, `::test_count_of_cited_receipts_is_allowed`, `::test_numbers_echoed_from_the_question_pass`, `::test_question_numbers_do_not_excuse_other_numbers`, `::test_question_numbers_do_not_excuse_wrong_dates`, `::test_grounding_fixes_do_not_reject_honest_answers`, `::test_grounding_fixes_reject_unverifiable_forms`, `::test_a_cited_id_is_blanked_only_as_a_whole_token`, `::test_cited_id_is_blanked_even_at_the_end_of_a_sentence`; `tests/unit/test_security.py::test_unchecked_number_forms_are_not_accepted`, `::test_an_id_shaped_like_an_amount_cannot_hide_an_invented_number`; grounding property in `tests/unit/test_properties.py` |
| Numbered-list markers ignored only in a real 1..n list | `tests/unit/test_answer.py::test_numbered_lists_do_not_fail_grounding`, `::test_marker_like_numbers_outside_a_list_are_still_checked`, `::test_strip_list_markers_keeps_amounts` |
| Fallbacks: one retry with the problems, then `could_not_verify`; transport errors → `llm_error`; empty retrieval never calls the model | `tests/unit/test_answer.py::test_retry_once_with_the_problems_then_accept`, `::test_two_failures_give_could_not_verify`, `::test_llm_error_then_success`, `::test_llm_error_twice`, `::test_unreachable_server_gives_llm_error`, `::test_empty_retrieval_never_calls_the_model`; `tests/unit/test_failures.py` |

---

## 7. Answer generation

```text
$ uv run python scripts/bench.py llm                             # 11_bench_llm.txt
{"model": "qwen3:4b", "receipts": 3, "wall_s": 159.5, "load_s": 6.4,
 "prompt_tokens": 2269, "prompt_s": 127.0, "prompt_tokens_per_s": 17.9,
 "generated_tokens": 139, "generation_s": 25.7, "generation_tokens_per_s": 5.4,
 "answer": "The total at BEYOND BROTHERS HARDWARE was MYR 599.45 on 2018-03-14, MYR 67.85 on 2017-11-10, and MYR 63.60 on 2018-02-05."}

$ { date -u +%FT%TZ; ollama ps; ps -o rss=,cmd= -C ollama | awk '{printf "%.2f GB %s %s\n",$1/1048576,$2,$3}'; }   # 13_ollama_ps.txt
2026-12-03T12:21:01Z
NAME        ID              SIZE      PROCESSOR    CONTEXT    UNTIL
qwen3:4b    359d7dd4bcda    4.1 GB    100% CPU     8192       2 minutes from now
0.06 GB /usr/local/bin/ollama serve
4.02 GB /usr/local/bin/ollama runner
```

`bench.py llm` unloads the model first (`keep_alive: 0`), so the prompt cache is empty and the
load is part of the run.

| README claim | Evidence |
|---|---|
| Prompt/generation/load/wall table | above |
| Full-system answer time: mean 49.1, median 35.8, p95 119.2, max 174.6 s | `results.json` → `systems.full.latency_s.answer`: `{"n": 158, "mean": 49.1, "p50": 35.8, "p95": 119.2, "max": 174.6}` |
| Model shown 1 receipt for 72 questions, 2 for 17, 3 for 46; 23 never called it | counted from `run2/full.jsonl` (`min(3, len(ranking))` per question): `{1: 72, 2: 17, 3: 46, 0: 23}` |
| Ollama runner 4.02 GB RSS at `num_ctx=8192` (`ollama ps` 4.1 GB) | above |
| API process 3.05 GB without the reranker | §4 |
| With 5 receipts (M4) the two questions took 475 s and 708 s | M4 measurement, not re-run: `RAG_RERANK_TOP_N=5`, timeout 900 s: `475.0 s` (paint, `not_found`) and `708.3 s` |

---

## 8. Evaluation

The evaluation ran in the clean room:

```text
$ uv run python scripts/eval.py --out data/eval/run2             # 06_eval.log
… {"msg": "eval progress", "n": 973, "of": 973, "system": "no_amount_note", "qid": "A6-010", "mode": "answer", "status": "not_found", "seconds": 26.233, "elapsed_s": 18644, "eta_s": 0}
reports: data/eval/run2/report.md, data/eval/run2/handcheck.md, data/eval/run2/results.json
eval exit=0
$ grep -c llm_error data/eval/run2/*.jsonl                       # 0 in every system file
$ grep -ci 'error\|resume' data/cleanroom-logs/06_eval.log
0
```

`elapsed_s 18644` is 5 h 10.7 min ("5 h 11 min"). Every README table in "Results" is copied
from `data/cleanroom/data/eval/run2/report.md`:

```text
158 golden questions; answer subset of 30 (fixed seed, stratified by template), shared by every ablation.
| A1 vendor total | 30 |  | A2 vendor + date | 25 |  | A3 date lookup | 15 |  | A4 exact amount | 15 |
| A5 item in OCR | 12 |  | A6 vendor + amount | 10 |  | U1 below-threshold vendor | 12 |
| U2 invented vendor | 8 | | U3 wrong date | 6 | | U4 below-threshold receipt | 4 | | V vague | 21 |

| System | n | recall@1 | recall@3 | recall@5 | recall@20 | hit@3 | MRR | nDCG@10 |
| full system | 128 | 73.6 | 85.6 | 88.2 | 93.8 | 96.1 | 0.947 | 0.924 |
| with reranker | 128 | 69.9 | 80.7 | 83.5 | 93.8 | 92.2 | 0.892 | 0.882 |
| dense only (no BM25) | 128 | 71.4 | 81.9 | 84.9 | 90.7 | 93.8 | 0.934 | 0.905 |
| BM25 only (no dense) | 128 | 72.8 | 83.0 | 85.4 | 89.5 | 93.0 | 0.906 | 0.877 |
| no metadata filters | 128 | 42.1 | 60.7 | 71.1 | 88.6 | 73.4 | 0.676 | 0.689 |
| multi-query on | 128 | 73.9 | 85.8 | 88.8 | 94.0 | 96.1 | 0.957 | 0.935 |
| *ceiling: a perfect ranking* | 128 | 78.0 | 91.2 | 94.3 | 98.4 | 100.0 | 1.000 | 1.000 |

Retrieval, answerable only (recall@3 | hit@3 | MRR): full 96.6 | 97.2 | 0.971 · with reranker 92.4 | 93.5 | 0.932 ·
dense only 91.3 | 93.5 | 0.935 · BM25 only 96.4 | 98.1 | 0.971 · no filters 66.8 | 70.1 | 0.646 · multi-query 96.7 | 98.1 | 0.972
Retrieval, vague only: full 29.4 | 90.5 | 0.827 · with reranker 21.0 | 85.7 | 0.686 · dense only 33.9 | 95.2 | 0.929 ·
BM25 only 14.5 | 66.7 | 0.574 · no filters 29.4 | 90.5 | 0.827 · multi-query 30.2 | 85.7 | 0.881
Unanswerable with empty retrieval: 73.3 for every system except no metadata filters (0.0)

| Stratum | n | correct | answered | all totals stated | citation precision (answered) | could not verify | LLM error |
| answerable | 107 | 94.4 | 96.3 | 86.9 | 99.5 | 0.9 | 0.0 |
| unanswerable | 30 | 100.0 | 0.0 | - | - | 0.0 | 0.0 |
| vague | 21 | 81.0 | 95.2 | - | 90.0 | 0.0 | 0.0 |
| all | 158 | 93.7 | 77.8 | 86.9 | 98.0 | 0.6 | 0.0 |

| System | n | correct (all) | answerable | unanswerable | vague | could not verify | LLM error | mean answer time (s) |
| full system | 30 | 90.0 | 95.0 | 100.0 | 50.0 | 0.0 | 0.0 | 48.7 |
| with reranker | 30 | 90.0 | 90.0 | 100.0 | 75.0 | 0.0 | 0.0 | 52.8 |
| dense only (no BM25) | 30 | 90.0 | 90.0 | 100.0 | 75.0 | 0.0 | 0.0 | 48.3 |
| BM25 only (no dense) | 30 | 83.3 | 90.0 | 100.0 | 25.0 | 0.0 | 0.0 | 47.2 |
| no metadata filters | 30 | 53.3 | 45.0 | 83.3 | 50.0 | 0.0 | 0.0 | 94.3 |
| multi-query on | 30 | 90.0 | 95.0 | 100.0 | 50.0 | 0.0 | 0.0 | 50.9 |

| Questions | correct with the note | correct without | only right with | only right without |
| 25 | 100.0 | 68.0 | A6-001, A6-002, A6-003, A6-006, A6-007, A6-008, A6-009, A6-010 | - |
```

| README claim | Evidence |
|---|---|
| Golden set is built from SQL, deterministic, with the stated templates | `tests/unit/test_evaluate.py::test_strata_and_ids`, `::test_build_is_deterministic`, `::test_vendor_total_uses_single_receipt_unambiguous_vendors`, `::test_multi_receipt_group_has_every_receipt_and_total`, `::test_date_lookup_and_exact_amount_match_sql`, `::test_item_and_vendor_amount_templates`, `::test_unanswerable_templates`, `::test_vague_rules_and_errors` |
| A2 = 10 multi-receipt groups + 4 rescans + 11 single receipts | `run2/golden.jsonl`: 25 A2 questions, 14 with 2–3 records; their `note` is `multi-receipt (vendor, date) group` (A2-001, 002, 003, 006, 008, 010–014) or `the same receipt scanned twice (one relevance class)` (A2-004, 005, 007, 009) |
| Templated questions have 1–3 relevant receipts | `run2/golden.jsonl`, answerable: `{1: 81, 2: 19, 3: 7}` relevant receipts per question |
| Identical receipts and rescans form one class; the identical pair is in U4-001 | `tests/unit/test_evaluate.py::test_identical_receipts_share_a_class`, `::test_identical_receipts_count_once`, `::test_known_rescans_share_a_class`; `run2/golden.jsonl` U4-001 note: `3 below-threshold receipts, 2 distinct (content hash)` |
| GST aliases: 21 spellings merged, 14 labels excluded | `golden.vendor_aliases` over the clean-room database: `labels mapped to another spelling: 21 \| canonical targets: 17 \| excluded labels: 14` |
| Review before M7: three reviewers, 26 confirmed issues fixed | M7 process record (a multi-agent review run, not re-run). Its fixes are in `src/invoice_rag/golden.py` (`ITEM_EXTRA`, `NEAR_DUPLICATES`, the `VAGUE` rules) and pinned by the golden-set tests above |
| "Correct" definitions; citation metrics over answered questions only | `evaluate.answer_metrics` docstring and code; `tests/unit/test_evaluate.py::test_correct_depends_on_what_the_template_asks`, `::test_citation_metrics_only_for_answered_questions`, `::test_answer_metrics`, `::test_answer_metrics_details` |
| Retrieval metrics and the ceiling row | `tests/unit/test_evaluate.py::test_retrieval_metrics_by_hand` |
| Crash-safe checkpoints, `--resume`, retries of failed rows, refuses changed settings | `tests/unit/test_evaluate.py::test_full_run_then_crash_and_resume`, `::test_checkpoint_ignores_a_truncated_line_and_repairs_it`, `::test_failed_rows_are_retried_on_resume`, `::test_resume_refuses_changed_settings` |
| Fixed-seed stratified subset of 30, shared by every ablation | `tests/unit/test_evaluate.py::test_subset_is_stratified_deterministic_and_sized`; `run2/manifest.json` |
| The amount-note ablation answers the 25 amount-filtered questions | `tests/unit/test_evaluate.py::test_plan_orders_work_and_targets_the_note_ablation`; `amount_qids` in `run2/manifest.json` |
| Unanswerable questions with filters never reach the model | `tests/unit/test_evaluate.py::test_unanswerable_with_filters_never_reaches_the_model`; 73.3 % above |
| "What still fails" list | the full system's 10 wrong answers, scored with `evaluate.answer_metrics` over `run2/full.jsonl` (see below) |
| Hand check 20/20 agree; V-019 note | `run2/handcheck_marks.json`: 20 entries, all `"mark": "agree"`; V-019: `"cites a September 2017 receipt; the rule counts October-December. Borderline wording, but scored as the rule says"` |
| Comparison with M7: answerable 89.3 → 94.4, vague 61.9 → 81.0; 154 vs 158 questions | `data/eval/run1/report.md`: `154 golden questions…`, `answerable | 103 | 89.3 …`, `vague | 21 | 61.9 …` |

The full system's wrong answers, scored by `evaluate.answer_metrics` (ranks are of the first
relevant classes, 1 = top):

```text
A2-018 | How much did I spend at Gl Handicraft & Tail Oring on 2018-03-27? | status not_found | cites [] | rel ['X51006350750'] | ranks []
A5-001 | Which receipts include pencil? | status could_not_verify | cites [] | rel ['X51005806703'] | ranks [2]
A5-003 | Which receipts have grease on them? | status not_found | cites [] | rel ['X00016469672'] | ranks [5]
A5-007 | Which receipts include stapler? | status not_found | cites [] | rel ['X51005568855'] | ranks [7]
A5-009 | Which receipts have flower on them? | status answered | cites ['X51005806678', 'X51006008166'] | rel ['X51005806678', 'X51005806679', 'X51006008057'] | ranks [1, 3, 11]
A5-012 | Which receipts have nail on them? | status answered | cites ['X51005663324', 'X51005676536'] | rel ['X51005663297', 'X51005663324', 'X51005676536'] | ranks [1, 2]
V-003 | What did I spend at bookshops? | status not_found | cites [] | rel [...3 receipts] | ranks [5, 7, 17]
V-016 | Did I buy any tools? | status answered | cites ['X00016469672', 'X51006311780'] | rel [...7 receipts] | ranks [1, 7, 9, 18]
V-019 | Receipts from late 2017 | status answered | cites ['X51006857660', 'X51006555072'] | rel [...24 receipts] | ranks [3, 7, 9, 16, 18]
V-021 | What was my most expensive receipt? | status answered | cites ['X51005568855'] | rel ['X51005806678'] | ranks []
```

From the clean-room database: `X51006350750` is `GL HANDICRAFT & TAII ORING`. `X51006008166` is
`FLORISM DE ART`; its OCR text does not contain `FLOWER`. `X51005663297` is
`BEYOND BROTHERS HARDWARE`; its text contains `PAKU`, not `NAIL`. `X51006311780` is
`MR. D.I.Y. (KUCHAI) SDN BHD`. `X51006857660` is dated `2017-09-13`.

---

## 9. Tests

```text
$ (time scripts/check.sh --all) > data/m8-logs/check_all_final.log 2>&1   # working tree, 2026-12-03, after all M8 edits
All checks passed!
48 files already formatted
Success: no issues found in 47 source files
collected 611 items
...
TOTAL                            1903     21    99%
Required test coverage of 85.0% reached. Total coverage: 98.90%
================= 611 passed, 3 warnings in 321.42s (0:05:21) ==================
real	5m27.383s
exit=0

$ uv run pytest -m "" --collect-only -q | grep :: | sed 's/::.*//' | sort | uniq -c
  7 tests/integration/test_answer_models.py     64 tests/unit/test_answer.py
  2 tests/integration/test_api_models.py        14 tests/unit/test_api_contract.py
  2 tests/integration/test_cli.py               66 tests/unit/test_api.py
  7 tests/integration/test_embed_index.py        8 tests/unit/test_config.py
 10 tests/integration/test_retrieve_models.py    8 tests/unit/test_download_data.py
  3 tests/integration/test_security_models.py   36 tests/unit/test_evaluate.py
                                                22 tests/unit/test_failures.py
                                                64 tests/unit/test_filters.py
                                                12 tests/unit/test_index.py
                                                27 tests/unit/test_llm.py
                                                 7 tests/unit/test_logs.py
                                                11 tests/unit/test_multiquery.py
                                                54 tests/unit/test_parsing.py
                                                13 tests/unit/test_pipeline.py
                                               102 tests/unit/test_properties.py
                                                24 tests/unit/test_records_store.py
                                                28 tests/unit/test_retrieve.py
                                                20 tests/unit/test_security.py

$ uv run pytest -q                      # unit tests only
580 passed, 31 deselected in 17.23s     # wall 18.85s

$ .venv/bin/pytest tests/unit/test_config.py --cov=invoice_rag -q -p no:cacheprovider; echo $?
FAIL Required test coverage of 85.0% not reached. Total coverage: 2.31%
8 passed in 0.47s
1
```

| README claim | Evidence |
|---|---|
| ruff and format clean; `mypy --strict` clean on 47 files | first three lines above |
| 611 passed (580 unit, 31 integration), 321 s in pytest, 5 min 27 s wall, 98.90 % | above; the per-file counts add up to 580 + 31 |
| Gate 85 % in `pyproject.toml`; a 2.31 % run fails with exit code 1 | `pyproject.toml` `[tool.coverage.report] fail_under = 85`; the last command above |
| The same 611 pass in the clean room (303 s, 98.90 %) | `05_check_all.log` (§1). That run predates `verify_claims.py` and `bench.py`, so it formatted 46 files and type-checked 45 |
| Unit tests use stand-ins only where our own logic is tested; SQLite, FTS5 and Qdrant are real | the stand-ins are defined in the unit test files themselves: `HashEmbedder` (`tests/unit/test_index.py`), `BagEmbedder` and `LengthScorer` (`tests/unit/test_retrieve.py`), `FakeLLM` (several files), and `FakeRetriever` with fixed hits for the answer logic (`tests/unit/test_answer.py`, `tests/unit/test_security.py`). SQLite, FTS5 and embedded Qdrant are never replaced; tests that need them open real ones in `tmp_path`. The integration files load the real models (`tests/integration/test_embed_index.py::test_model_identity`, `tests/integration/test_retrieve_models.py::test_reranker_identity`) |
| Hypothesis properties (RRF, FTS5 safety, filter extraction, grounding) | `tests/unit/test_properties.py` (102 collected), `tests/unit/test_retrieve.py::test_rrf_output_is_the_union_without_duplicates`, `::test_rrf_ignores_list_order`, `::test_rrf_first_everywhere_is_first`, `::test_any_text_is_a_valid_fts_query`, `tests/unit/test_filters.py::test_extract_never_raises` |
| The 7 M6 bugs, each pinned by a test and fixed | the tests listed in `tests/README.md` ("Bugs found and fixed in M6"), all passing above |
| Reverting any single M6 fix fails its test (12 of 12); every new M6 test kills a mutant | M6 process record (scratch-copy mutations), not re-run in M8 |
| Prompt injection against the real model | `tests/integration/test_security_models.py::test_injected_receipt_text_cannot_break_the_guarantees`, `::test_api_sources_show_stored_totals`, passing above |

---

## 10. Known limitations

| README claim | Evidence |
|---|---|
| Exact search, not HNSW | §6 (qdrant-client source lines) |
| Partial vendor names don't filter; Gardenia ranked first anyway | `tests/unit/test_filters.py::test_vendor_no_match`; `report.md` vague table: `V-012 Receipts from Gardenia (8 relevant) \| 1 \| 1 \| 1 \| 1 \| 1 \| 1`, and V-012 is not among the wrong answers in §8 |
| OCR-typo labels escape the vendor filter (A2-018) | §8 |
| Answer latency figures | §7 |
| Only 3 receipts reach the model | `RAG_RERANK_TOP_N` default 3 (`tests/unit/test_config.py::test_defaults`); `tests/unit/test_retrieve.py::test_rerank_reorders_and_cuts_to_top_n` |
| Answers may copy `[receipt id=…]` labels | e.g. `data/eval/run1/full.jsonl` A6-004: `"The Print Expert receipts over RM 109 are: [receipt id=X51006008082] …"` |
| Sums fail grounding by design | `tests/unit/test_answer.py::test_listing_totals_instead_of_summing_passes`, `::test_ungrounded_answers_fail` |
| A copied uncited id is checked as text | `tests/unit/test_answer.py::test_an_uncited_id_in_the_answer_is_checked_as_text_documented_side_effect` |
| Reranker lowers retrieval; 2.4 s per question | §8 retrieval table; §6 reranking row |
| No aggregates or relative dates | §8: V-019, V-021 |
| Model can mis-compare amounts; the note fixes 8 of 25 | §6 (run1 A6-001/002 drafts); §8 amount-note table |
| Grounding is lexical | `tests/unit/test_answer.py::test_number_planted_in_receipt_text_passes_grounding_known_limitation`; `tests/unit/test_api.py::test_sources_carry_the_header_total_even_if_the_answer_repeats_planted_text` |
| Single process, one request at a time | `tests/unit/test_index.py::test_open_qdrant_twice_is_refused`, `tests/unit/test_api.py::test_queries_queue_on_one_worker_thread` |
| Docker unverified | §5 |
| No cancellation | design: the worker job is not interruptible; no test claims otherwise |
| Vendor names are trusted | follows from `filters` matching every stored vendor name (`tests/unit/test_filters.py::test_vendor_match`); security cases in `tests/unit/test_security.py` |
| qdrant-client `ResourceWarning`s | the 3 warnings in every test run (§1, §9). M6 traced every unclosed connection to `qdrant_client/local/persistence.py` (lines 53 and 67 in 1.20.0), none to this project; not re-run |

---

## 11. Licences

| README claim | Evidence |
|---|---|
| Code: MIT | `LICENSE`: `MIT License` · `Copyright (c) 2026 KNRaghul` |
| SROIE mirror CC-BY-4.0 | Hub API `jsdnrs/ICDAR2019-SROIE license: ['cc-by-4.0']` (`08_env.txt`) |
| Qwen3-Embedding-0.6B Apache-2.0; bge-reranker-base MIT | Hub API `Qwen/Qwen3-Embedding-0.6B license: apache-2.0`, `BAAI/bge-reranker-base license: mit` (`08_env.txt`) |
| Qwen3 4B / 1.7B Apache-2.0 | `ollama show qwen3:4b --license` and `ollama show qwen3:1.7b --license` both begin `Apache License / Version 2.0, January 2004` |

---

## 12. Not verified

- **Docker.** No daemon was available; only `docker compose config` was run (§5).
- **vLLM.** The OpenAI-compatible backend was tested against Ollama's `/v1` endpoint only.
- **The original SROIE terms.** The RRC site failed TLS verification (§2); the licence is the
  mirror's statement.
- **Earlier-milestone measurements not re-run in M8** are marked where they appear:
  - the batch-size comparison (M2);
  - the 5-receipt latencies (M4);
  - the M6 mutation checks and the qdrant-client tracer;
  - the M7 review of the golden set.

---

## 13. The index comparison script

`data/m8-logs/compare_index.py`, run with the working tree's environment:

```python
"""Compare two built indexes (Qdrant + FTS5 + records): python compare_index.py <data_a> <data_b>"""

import sqlite3
import sys
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient


def points(path: Path) -> dict[str, tuple[np.ndarray, dict]]:
    c = QdrantClient(path=str(path / "qdrant"))
    try:
        (name,) = [x.name for x in c.get_collections().collections]
        out, offset = {}, None
        while True:
            batch, offset = c.scroll(name, limit=256, offset=offset, with_vectors=True,
                                     with_payload=True)
            for p in batch:
                out[str(p.id)] = (np.asarray(p.vector, dtype=np.float64), p.payload)
            if offset is None:
                return out
    finally:
        c.close()


def rows(path: Path, sql: str) -> list[tuple]:
    with sqlite3.connect(path / "invoices.db") as conn:
        return sorted(conn.execute(sql).fetchall())


a, b = Path(sys.argv[1]), Path(sys.argv[2])
pa, pb = points(a), points(b)
print("points:", len(pa), len(pb), "same ids:", pa.keys() == pb.keys())
diff = max(float(np.abs(pa[k][0] - pb[k][0]).max()) for k in pa)
print("max |vector difference|:", diff)
print("payloads identical:", all(pa[k][1] == pb[k][1] for k in pa))
fts = "SELECT id, content_hash, text FROM records_fts"
print("FTS rows:", len(rows(a, fts)), "identical:", rows(a, fts) == rows(b, fts))
rec = "SELECT * FROM records"
print("records:", len(rows(a, rec)), "identical:", rows(a, rec) == rows(b, rec))
meta = "SELECT * FROM meta"
print("meta identical:", rows(a, meta) == rows(b, meta))
```
