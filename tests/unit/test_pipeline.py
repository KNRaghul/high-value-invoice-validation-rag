"""Pure orchestration helpers in pipeline.py (the rest is exercised through the API and CLI)."""

from typing import Any

import pytest

from invoice_rag import pipeline

COUNTS = {"records": 8, "high_value": 4, "indexed": 4, "threshold": 79.5, "index_ready": True}
LLM_OK = {"backend": "ollama", "reachable": True, "models_missing": [], "error": None}


@pytest.mark.parametrize(
    ("counts", "llm", "status"),
    [
        (COUNTS, LLM_OK, "ok"),
        ({**COUNTS, "index_ready": False, "indexed": 0}, LLM_OK, "degraded"),
        ({**COUNTS, "indexed": 3}, LLM_OK, "degraded"),  # stale index
        ({**COUNTS, "high_value": 0, "indexed": 0}, LLM_OK, "degraded"),  # nothing to search
        (COUNTS, {**LLM_OK, "reachable": False}, "degraded"),
        (COUNTS, {**LLM_OK, "models_missing": ["qwen3:4b"]}, "degraded"),
        (COUNTS, {**LLM_OK, "models_missing": ["qwen3:1.7b"]}, "ok"),
    ],
)
def test_health(counts: dict[str, Any], llm: dict[str, Any], status: str) -> None:
    out = pipeline.health(counts, llm, "qwen3:4b")
    assert out == {"status": status, **counts, "llm": llm}


class Models:
    def __init__(self, names: list[str]) -> None:
        self.names = names

    def models(self) -> list[str]:
        return self.names


@pytest.mark.parametrize(
    ("available", "missing"),
    [
        (["qwen3:4b", "qwen3:1.7b"], []),
        (["qwen3:4b"], ["qwen3:1.7b"]),
        ([], ["qwen3:4b", "qwen3:1.7b"]),
    ],
)
def test_llm_status_model_matching(available: list[str], missing: list[str]) -> None:
    from invoice_rag.config import Settings

    c: Any = type("C", (), {"settings": Settings(_env_file=None), "llm": Models(available)})()
    assert pipeline.llm_status(c)["models_missing"] == missing


def test_llm_status_accepts_implicit_latest_tag() -> None:
    from invoice_rag.config import Settings

    s = Settings(_env_file=None, answer_model="qwen3", rewrite_model="qwen3")
    c: Any = type("C", (), {"settings": s, "llm": Models(["qwen3:latest"])})()
    assert pipeline.llm_status(c)["models_missing"] == []


def test_quiet_model_loading_disables_progress_bars() -> None:
    from huggingface_hub.utils import are_progress_bars_disabled  # type: ignore[attr-defined]
    from transformers.utils import logging as hf_logging

    pipeline._quiet_model_loading()
    assert are_progress_bars_disabled()
    assert not hf_logging.is_progress_bar_enabled()
