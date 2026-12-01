"""Prometheus metrics for the API, on a registry owned by each app instance."""

from dataclasses import dataclass
from typing import Any

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    GCCollector,
    Histogram,
    PlatformCollector,
    ProcessCollector,
)

# CPU latencies run from milliseconds (BM25) to minutes (LLM prompt processing).
_SECONDS = (0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 180, 240, 300, 600)


@dataclass
class Metrics:
    registry: CollectorRegistry
    requests: Counter
    request_seconds: Histogram
    queries: Counter
    stage_seconds: Histogram
    ingested_rows: Counter
    worker_jobs: Gauge
    records: Gauge
    high_value: Gauge
    indexed: Gauge


def make_metrics() -> Metrics:
    r = CollectorRegistry()
    ProcessCollector(registry=r)  # process_resident_memory_bytes, cpu seconds, open fds
    PlatformCollector(registry=r)
    GCCollector(registry=r)
    return Metrics(
        registry=r,
        requests=Counter(
            "invoice_rag_http_requests",
            "HTTP requests by route template and status code.",
            ["method", "route", "status"],
            registry=r,
        ),
        request_seconds=Histogram(
            "invoice_rag_http_request_duration_seconds",
            "HTTP request latency, including time queued for the worker.",
            ["route"],
            buckets=_SECONDS,
            registry=r,
        ),
        queries=Counter(
            "invoice_rag_queries",
            "Answered /query requests by result status.",
            ["status"],
            registry=r,
        ),
        stage_seconds=Histogram(
            "invoice_rag_stage_duration_seconds",
            "Per-stage latency of /query (filters, embed, dense, bm25, fuse, rerank, llm, ...).",
            ["stage"],
            buckets=_SECONDS,
            registry=r,
        ),
        ingested_rows=Counter("invoice_rag_ingested_rows", "Rows received by /ingest.", registry=r),
        worker_jobs=Gauge(
            "invoice_rag_worker_jobs",
            "Jobs on the single worker thread: the running one plus those queued.",
            registry=r,
        ),
        records=Gauge("invoice_rag_records", "Records in SQLite.", registry=r),
        high_value=Gauge("invoice_rag_high_value_records", "High-value records.", registry=r),
        indexed=Gauge("invoice_rag_indexed_vectors", "Vectors in Qdrant.", registry=r),
    )


def observe_query(m: Metrics, result: dict[str, Any]) -> None:
    m.queries.labels(result["status"]).inc()
    for stage, ms in result["timings_ms"].items():
        m.stage_seconds.labels(stage).observe(ms / 1000)


def set_counts(m: Metrics, counts: dict[str, Any]) -> None:
    m.records.set(counts["records"])
    m.high_value.set(counts["high_value"])
    m.indexed.set(counts["indexed"])
