from pathlib import Path

import pytest
from pydantic import ValidationError

from invoice_rag.config import Settings


def test_defaults() -> None:
    s = Settings(_env_file=None)
    assert s.high_value_percentile == 75
    assert (s.top_k_dense, s.top_k_bm25, s.rrf_k, s.rerank_top_n) == (20, 20, 60, 3)
    assert s.llm_timeout_s == 300.0
    assert s.multi_query is False
    assert s.n_queries == 3
    assert s.llm_backend == "ollama"
    assert s.llm_temperature == 0.0
    assert s.currency == "MYR"
    assert s.db_path == Path("data/invoices.db")
    assert s.embed_max_seq_length == 1024
    assert s.embed_revision == "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_HIGH_VALUE_PERCENTILE", "90")
    monkeypatch.setenv("RAG_MULTI_QUERY", "true")
    monkeypatch.setenv("RAG_RERANK_TOP_N", "4")
    monkeypatch.setenv("RAG_LLM_BACKEND", "openai")
    monkeypatch.setenv("RAG_LLM_BASE_URL", "http://vllm:8000/v1")
    s = Settings(_env_file=None)
    assert s.high_value_percentile == 90
    assert s.multi_query is True
    assert s.rerank_top_n == 4
    assert s.llm_backend == "openai"
    assert s.llm_base_url == "http://vllm:8000/v1"


def test_env_file(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("RAG_RRF_K=10\nRAG_ANSWER_MODEL=qwen3:1.7b\n")
    s = Settings(_env_file=env)
    assert s.rrf_k == 10
    assert s.answer_model == "qwen3:1.7b"


@pytest.mark.parametrize(
    ("var", "value"),
    [
        ("RAG_HIGH_VALUE_PERCENTILE", "100"),
        ("RAG_HIGH_VALUE_PERCENTILE", "0"),
        ("RAG_RRF_K", "0"),
        ("RAG_LLM_BACKEND", "vllm-native"),
        ("RAG_RERANK_TOP_N", "zero"),
    ],
)
def test_invalid_values_rejected(var: str, value: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(var, value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
