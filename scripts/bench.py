"""Re-measure the README's timing claims on this machine and print them as JSON.

    uv run python scripts/bench.py dtype     # embedder: float32 vs bfloat16 speed and agreement
    uv run python scripts/bench.py llm       # Ollama's own prompt/generation timings, cache cleared

Run with nothing else busy on the CPU (the README's numbers were measured that way).
"""

import argparse
import json
import time
from contextlib import closing
from typing import Any

from invoice_rag import store
from invoice_rag.config import Settings


def dtype(s: Settings, n: int) -> dict[str, Any]:
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    with closing(store.connect(s.db_path)) as conn:
        texts = [r.serialise() for r in store.high_value_records(conn)[:n]]
    out: dict[str, Any] = {"documents": len(texts), "max_seq_length": s.embed_max_seq_length}
    vecs = {}
    for name, dt in (("float32", torch.float32), ("bfloat16", torch.bfloat16)):
        model = SentenceTransformer(
            s.embed_model, revision=s.embed_revision, device="cpu", model_kwargs={"dtype": dt}
        )
        model.max_seq_length = s.embed_max_seq_length
        model.encode(texts[:1], show_progress_bar=False)  # warm-up
        t0 = time.perf_counter()
        v = model.encode(texts, batch_size=1, normalize_embeddings=True, show_progress_bar=False)
        seconds = time.perf_counter() - t0
        vecs[name] = np.asarray(v, dtype=np.float32)
        out[name] = {"seconds": round(seconds, 1), "docs_per_s": round(len(texts) / seconds, 3)}
    out["bf16_slowdown"] = round(out["bfloat16"]["seconds"] / out["float32"]["seconds"], 2)
    cos = (vecs["float32"] * vecs["bfloat16"]).sum(axis=1)
    out["cosine_min"] = round(float(cos.min()), 4)
    return out


def llm(s: Settings, ids: list[str]) -> dict[str, Any]:
    import httpx

    from invoice_rag.answer import ANSWER_SCHEMA, build_messages

    with closing(store.connect(s.db_path)) as conn:
        records = store.get_records(conn, ids)
    question = "What was the total at BEYOND BROTHERS HARDWARE?"
    body = {
        "model": s.answer_model,
        "messages": build_messages(question, records),
        "stream": False,
        "think": False,
        "format": ANSWER_SCHEMA,
        "options": {"temperature": 0, "seed": 0, "num_ctx": s.llm_num_ctx},
    }
    # unload the model first, so its prompt cache is empty and the load is part of the run
    httpx.post(f"{s.llm_base_url}/api/generate", json={"model": s.answer_model, "keep_alive": 0})
    t0 = time.perf_counter()
    d = httpx.post(f"{s.llm_base_url}/api/chat", json=body, timeout=900).json()
    wall = time.perf_counter() - t0
    ns = 1e9
    return {
        "model": s.answer_model,
        "receipts": len(records),
        "wall_s": round(wall, 1),
        "load_s": round(d["load_duration"] / ns, 1),
        "prompt_tokens": d["prompt_eval_count"],
        "prompt_s": round(d["prompt_eval_duration"] / ns, 1),
        "prompt_tokens_per_s": round(d["prompt_eval_count"] / (d["prompt_eval_duration"] / ns), 1),
        "generated_tokens": d["eval_count"],
        "generation_s": round(d["eval_duration"] / ns, 1),
        "generation_tokens_per_s": round(d["eval_count"] / (d["eval_duration"] / ns), 1),
        "answer": json.loads(d["message"]["content"])["answer"],
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("what", choices=["dtype", "llm"])
    p.add_argument("--n", type=int, default=16, help="dtype: documents to embed")
    p.add_argument(
        "--ids",
        default="X51005663297,X51005675914,X51005677339",
        help="llm: receipts to put in the prompt (default: the 3 BEYOND BROTHERS receipts)",
    )
    args = p.parse_args()
    s = Settings()
    out = dtype(s, args.n) if args.what == "dtype" else llm(s, args.ids.split(","))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
