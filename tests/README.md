# Tests

```bash
scripts/check.sh            # ruff, ruff format --check, mypy --strict, unit tests + coverage gate
scripts/check.sh --all      # the same plus the integration suite

uv run pytest                               # unit tests only (the default)
uv run pytest -m integration                # integration tests only
uv run pytest -m "" --cov=invoice_rag       # everything, with coverage (fails under 85 %)
```

## Suites and markers

| Suite | Marker | Needs | Run time (measured) |
|---|---|---|---|
| `tests/unit/` | none (run by default) | nothing: no network, no model downloads, no Ollama | ~19 s (580 tests: 17.2 s in pytest, 18.9 s wall) |
| `tests/integration/` | `integration` (skipped by default via `addopts = -m 'not integration'`) | the pinned Qwen3-Embedding-0.6B and bge-reranker-base in the Hugging Face cache, and a running Ollama with `qwen3:4b` and `qwen3:1.7b` | ~5 min (whole `--all` run: 321 s in pytest, 5 min 27 s wall) |

Set `HF_HUB_OFFLINE=1` once the models are cached, so model loading makes no network calls.

## What the unit tests may and may not replace

Unit tests use small deterministic **stand-ins only for the models**: a hash or bag-of-words
embedder, a length-based reranker, a scripted LLM, and `httpx.MockTransport` for the LLM HTTP
contract. Tests of the answer logic (`test_answer`, `test_security`) also hand it a fixed list of
retrieved receipts (`FakeRetriever`) instead of running retrieval, which `test_retrieve` and the
integration suite test. SQLite, SQLite FTS5 and embedded Qdrant are always real, in a temporary
folder. A unit test never claims to test model quality.

Integration tests use the real embedder, reranker and Ollama models, with nothing mocked. They
include a real `uvicorn` process that is stopped with SIGTERM while a query is running.

`tests/unit/test_download_data.py` replaces only `hf_hub_download` (the network). The fake
writes a tiny parquet file with an image column; reading it, dropping images, writing JSONL,
hashing and cleaning up all run for real.

## Where each required category lives

611 tests are collected: 580 unit and 31 integration. Counts are collected items, after
parametrisation.

| Category | Files (collected tests) | What they pin down |
|---|---|---|
| Unit | `test_parsing` (54), `test_records_store` (24), `test_config` (8), `test_index` (12), `test_filters` (64), `test_retrieve` (28), `test_answer` (64), `test_llm` (27), `test_multiquery` (11), `test_pipeline` (13), `test_logs` (7), `test_download_data` (8), `test_evaluate` (36) | parsing rules, threshold maths, incremental sync, filters, RRF, the ablation switches, grounding (including numbered-list markers), the amount note and when it is added, the reranker being off and not loaded by default, LLM clients, JSON logs, the download script, the golden set's ground truth against SQL, evaluation metrics, the stratified subset, the evaluation plan (the amount-note ablation runs only on amount-filtered questions), and a full evaluation run with a simulated crash and `--resume` |
| Hypothesis property | `test_properties` (102), plus properties in `test_filters`, `test_retrieve`, `test_answer` | grounding accepts exactly the cited receipts' numbers; every comparator phrase selects exactly the matching rows in SQLite; the threshold equals the inclusive percentile; hash follows the serialised text; `parse_date` / `parse_total` round-trip every format; date spans in any order; vendor names match whole words only; every month spelling; RRF union and order independence; any text is a safe FTS5 query |
| Integration (`-m integration`) | `test_embed_index` (7), `test_retrieve_models` (10), `test_answer_models` (7), `test_api_models` (2), `test_cli` (2), `test_security_models` (3) | real embedder, reranker, Ollama (both backends), multi-query, the API in-process and as a real uvicorn process (graceful SIGTERM), the CLI end to end |
| Failure | `test_failures` (22), plus failure cases in `test_api`, `test_llm`, `test_multiquery` | Ollama invalid JSON / HTTP 500 / transport errors through `/query` (status follows the last attempt); reranker crash → 500 with request id; corrupt SQLite and Qdrant lock held elsewhere → startup fails cleanly; failed ingest → `/health` degraded; CLI usage errors and missing or malformed input; no index → nothing printed, everything closed |
| Security | `test_security` (20), `test_security_models` (3, real model), plus hostile-input cases in `test_api` and the FTS5 sanitiser in `test_retrieve` | prompt injection in receipt text (no unshown citations, no numbers absent from cited receipts, `sources` shows stored totals); cross-receipt planted numbers; SQL injection through vendor names; field caps; regexes do not backtrack catastrophically on 1000-character adversarial input; validation errors never echo input |
| API contract | `test_api_contract` (14), `test_api` (66) | OpenAPI paths, methods and schemas; response fields and JSON types; JSON-only content types; Prometheus exposition parsed by `prometheus_client.parser`; `/health` body for every degraded reason; 404 / 405 / 422 shapes with request ids |

## Bugs found and fixed in M6

The M6 audit found these bugs. Each was first pinned by a test asserting the correct behaviour
(marked `xfail(strict=True)` until the fix), then fixed. The markers are gone: the tests now
pass. Reverting any one fix on a scratch copy makes its test fail.

| Id | Bug | Fix | Test |
|---|---|---|---|
| F1 | a write that failed under a SQLite lock left the API connection inside an open transaction | every worker job ends with `rollback()` (`api.py`) | `test_failures.py::test_failed_write_under_a_lock_does_not_keep_the_database_locked` |
| F2 | a SQLite error while re-opening the index after an ingest made `/query` return 503 until the next ingest | `_reopen_index` also catches `sqlite3.Error` (`pipeline.py`) | `test_failures.py::test_lock_during_ingest_reopen_self_heals` |
| SEC-01 | grounding blanked every shown id as a substring, so a key like `RM9999` hid an invented amount | only cited ids, as whole tokens (`answer.py`) | `test_security.py::test_an_id_shaped_like_an_amount_cannot_hide_an_invented_number`, `::test_ingested_id_shaped_like_an_amount_cannot_get_an_invented_total_answered`, `test_answer.py::test_a_cited_id_is_blanked_only_as_a_whole_token` |
| SEC-04 | amounts in words, leading-dot amounts and dates without a year escaped grounding | all three are checked; number words are allowed when they appear in a cited receipt or the question (`answer.py`) | `test_security.py::test_unchecked_number_forms_are_not_accepted`, `test_answer.py::test_grounding_fixes_*` |
| SEC-09 | date fragments from the question reached WARNING logs (91 records for one query) | `parse_date_quiet` next to `parse_date`, used for question and answer text (`parsing.py`, `filters.py`, `answer.py`) | `test_security.py::test_question_dates_do_not_reach_info_or_warning_logs`, `::test_one_query_cannot_flood_the_warning_log`, `test_parsing.py::test_parse_date_quiet_parses_the_same_without_warnings` |
| AC-3 | a failed download truncated the previous `sroie.jsonl` | write `sroie.jsonl.part`, rename it into place at the end (`scripts/download_data.py`) | `test_download_data.py::test_failed_download_keeps_the_previous_file_and_removes_the_temp_folder` |
| — | `store.connect` leaked its connection when the file was not a SQLite database | close on failure (`store.py`) | `test_records_store.py::test_connect_closes_the_connection_when_the_file_is_not_a_database` |
