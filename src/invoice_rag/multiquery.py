"""Multi-query expansion: the rewrite model proposes N paraphrases of the question.

Paraphrases are only extra search queries: filters always come from the original question.
Duplicates (case and whitespace-insensitive, including the original) are dropped. Any LLM or
schema error returns no paraphrases, so retrieval falls back to the original question alone.
"""

import logging

from pydantic import BaseModel, ConfigDict, ValidationError

from invoice_rag.llm import LLMClient, LLMError

log = logging.getLogger(__name__)

SYSTEM = (
    "You rewrite search queries for a receipt search engine. Given a question about receipts, "
    "write {n} different search queries that would find the receipts needed to answer it. "
    "Keep every vendor name, date and amount from the question exactly as written. "
    "Vary the wording: use synonyms, item names, or a shorter keyword form."
)


class Paraphrases(BaseModel):
    # hide_input_in_errors: the warning below must not copy model output (which echoes the
    # question) into WARNING logs; the question is logged at DEBUG only.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    queries: list[str]


def _key(q: str) -> str:
    return " ".join(q.casefold().split())


def paraphrase(question: str, llm: LLMClient, model: str, n: int) -> list[str]:
    messages = [
        {"role": "system", "content": SYSTEM.format(n=n)},
        {"role": "user", "content": question},
    ]
    try:
        raw = llm.chat_json(model, messages, Paraphrases.model_json_schema())
        queries = Paraphrases.model_validate_json(raw).queries
    except (LLMError, ValidationError) as e:
        log.warning("multi-query expansion failed, using the original question only: %s", e)
        return []
    seen = {_key(question)}
    out = []
    for q in queries:
        if q.strip() and _key(q) not in seen:
            seen.add(_key(q))
            out.append(q.strip())
    return out[:n]
