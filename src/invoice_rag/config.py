"""All runtime settings in one place.

Every field can be overridden by an environment variable with the ``RAG_`` prefix
(``RAG_HIGH_VALUE_PERCENTILE=90``, ``RAG_MULTI_QUERY=true``) or by a ``.env`` file.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # Paths
    raw_jsonl: Path = Path("data/raw/sroie.jsonl")
    db_path: Path = Path("data/invoices.db")
    qdrant_path: Path = Path("data/qdrant")

    # Dataset (SROIE, CC-BY-4.0, Hugging Face mirror pinned to one revision)
    dataset_repo: str = "jsdnrs/ICDAR2019-SROIE"
    dataset_revision: str = "bffe40c26759f3376ec2b3ae9031dbba54cd587c"
    currency: str = "MYR"  # dataset fact: every SROIE receipt is Malaysian

    # Scope: only records with total >= this percentile of all non-null totals are indexed
    high_value_percentile: float = Field(default=75.0, gt=0, lt=100)

    # Embeddings and reranker (same model + revision for documents and queries)
    embed_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embed_revision: str = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    embed_max_seq_length: int = Field(default=1024, ge=8)  # longest high-value receipt: 954 tokens
    embed_batch_size: int = Field(default=1, ge=1)  # fastest measured on this CPU (fp32)
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_revision: str = "2cfc18c9415c912f9d8155881c133215df768a70"

    # Retrieval
    top_k_dense: int = Field(default=20, ge=1)
    top_k_bm25: int = Field(default=20, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    rerank_candidates: int = Field(default=20, ge=1)
    rerank_top_n: int = Field(default=3, ge=1)  # LLM prompt cost: ~20 tok/s on this CPU
    multi_query: bool = False
    n_queries: int = Field(default=3, ge=1)
    # Retrieval stages. The reranker is off by default: in the M7 evaluation every retrieval
    # metric was better without it (MRR 0.959 vs 0.905) and it costs ~2 s per query on CPU.
    # The evaluation's ablations switch one stage at a time.
    use_reranker: bool = False
    use_dense: bool = True
    use_bm25: bool = True
    use_filters: bool = True
    # Tell the answer model that the receipts shown already satisfy the question's amount
    # condition, when a deterministic amount filter selected them (see answer.py).
    answer_amount_note: bool = True

    # Generation backend: native Ollama or any OpenAI-compatible server (e.g. vLLM)
    llm_backend: Literal["ollama", "openai"] = "ollama"
    llm_base_url: str = "http://localhost:11434"
    answer_model: str = "qwen3:4b"
    rewrite_model: str = "qwen3:1.7b"
    llm_temperature: float = 0.0
    llm_seed: int = 0
    llm_num_ctx: int = Field(default=8192, ge=512)  # 5 receipts of up to ~950 tokens + prompt
    llm_timeout_s: float = Field(default=300.0, gt=0)  # 3 full receipts measured 135 s

    # Logging (JSON lines on stderr)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @model_validator(mode="after")
    def _one_retriever_at_least(self) -> "Settings":
        if not (self.use_dense or self.use_bm25):
            raise ValueError("use_dense and use_bm25 cannot both be false")
        return self
