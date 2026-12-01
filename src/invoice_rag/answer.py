"""Grounded answering: retrieved receipts -> LLM JSON answer -> schema + grounding check.

The answer model must return ``{answer, citations, found}`` (validated with Pydantic). It is
accepted only when:

- every citation is the id of a receipt that was retrieved and shown to the model;
- ``found`` answers cite at least one receipt;
- every date in the answer equals the date of a cited receipt;
- every other number in the answer appears in a cited receipt (its serialised text, which
  includes the header total and the OCR body), appears in the user's question (an echoed
  "over RM 100" is the user's own number, not a claim), or equals the number of cited receipts.

On failure the model gets one retry with the problems listed; after that the result is
"could not verify". Sums across receipts are not in any receipt, so they fail the check by
design; the prompt asks the model to list each receipt's total instead. Nothing is sent to the
model when retrieval returns no receipts: the result is "not found".
"""

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

from invoice_rag.config import Settings
from invoice_rag.filters import _FULL_DATES
from invoice_rag.llm import LLMClient, LLMError, Message
from invoice_rag.multiquery import paraphrase
from invoice_rag.parsing import parse_date
from invoice_rag.records import Record
from invoice_rag.retrieve import Hit, Retrieval

NOT_FOUND = "No matching high-value receipt was found."
COULD_NOT_VERIFY = "Could not verify an answer against the retrieved receipts."
LLM_UNAVAILABLE = "The answer model is unavailable."

SYSTEM = """You answer questions about purchase receipts using ONLY the receipts given.
Rules:
- "answer" holds only the final, concise answer for the user. Never write step-by-step
  reasoning, analysis, or notes about what you are checking.
- Put the id of every receipt you used in "citations".
- Copy amounts and dates exactly as they appear in the receipts. Write dates as YYYY-MM-DD.
- Never add up, average or otherwise calculate amounts across receipts. When several receipts
  are relevant, list each receipt's vendor, date and total separately.
- If the receipts do not answer the question, set "found" to false and "citations" to [].
- Keep the answer to one to three sentences. Amounts are in MYR."""

_NUMBER = re.compile(r"(?<![\d.])\d+(?:,\d{3})*(?:\.\d+)?")


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str
    citations: list[str]
    found: bool


ANSWER_SCHEMA = Answer.model_json_schema()


class SearchesReceipts(Protocol):
    def retrieve(self, question: str, extra_queries: Sequence[str] = ()) -> Retrieval: ...


@dataclass
class Result:
    status: Literal["answered", "not_found", "could_not_verify", "llm_error"]
    answer: str
    citations: list[str]
    found: bool
    attempts: int
    retrieval: Retrieval
    queries: list[str]
    problems: list[str] = field(default_factory=list)
    draft: str | None = None  # last unverified model output, for debugging and evaluation
    timings_ms: dict[str, float] = field(default_factory=dict)


def numbers(text: str) -> list[float]:
    return [float(m.replace(",", "")) for m in _NUMBER.findall(text)]


def split_dates(text: str) -> tuple[list[str | None], str]:
    """Dates mentioned in ``text`` (ISO, or None if unparseable) and the text without them."""
    found: list[str | None] = []

    def take(m: re.Match[str]) -> str:
        if m.re is _FULL_DATES[2]:
            found.append(parse_date(f"{m[1]} {m[2]} {m[3]}"))
        elif m.re is _FULL_DATES[3]:
            found.append(parse_date(f"{m[1]} {m[2]}, {m[3]}"))
        else:
            found.append(parse_date(m[0]))
        return " "

    upper = text.upper()
    for rx in _FULL_DATES:
        upper = rx.sub(take, upper)
    return found, upper


def check_grounding(ans: Answer, hits: list[Hit], *, question: str = "") -> list[str]:
    """Problems that stop ``ans`` from being accepted; empty when it is grounded."""
    shown = {h.record.id: h.record for h in hits}
    problems = [f"citation {c!r} is not one of the receipts provided" for c in ans.citations]
    problems = [p for p, c in zip(problems, ans.citations, strict=True) if c not in shown]
    cited = [shown[c] for c in dict.fromkeys(ans.citations) if c in shown]
    if ans.found and not cited:
        problems.append("found is true but no receipt is cited")
    text = ans.answer
    for rid in shown:
        text = text.replace(rid, " ")
    dates, rest = split_dates(text)
    cited_dates = {r.date for r in cited}
    for d in dates:
        if d is None or d not in cited_dates:
            problems.append(f"date {d or '(unparseable)'} is not the date of a cited receipt")
    pool = {round(x, 2) for r in cited for x in numbers(r.serialise())}
    pool |= {round(r.total, 2) for r in cited if r.total is not None}
    pool |= {round(x, 2) for x in numbers(question)}
    for x in numbers(rest):
        if round(x, 2) not in pool and x != len(cited):
            problems.append(f"number {x:g} does not appear in any cited receipt")
    return problems


def build_messages(question: str, records: list[Record]) -> list[Message]:
    blocks = "\n\n".join(f"[receipt id={r.id}]\n{r.serialise()}" for r in records)
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Receipts:\n\n{blocks}\n\nQuestion: {question}"},
    ]


def answer_question(
    question: str, retriever: SearchesReceipts, llm: LLMClient, s: Settings
) -> Result:
    t0 = time.perf_counter()
    timings: dict[str, float] = {}
    extra = paraphrase(question, llm, s.rewrite_model, s.n_queries) if s.multi_query else []
    timings["multi_query"] = round((time.perf_counter() - t0) * 1000, 2)
    ret = retriever.retrieve(question, extra)
    queries = [question, *extra]
    timings["retrieve"] = round(sum(ret.timings_ms.values()), 2)
    if not ret.hits:
        return Result("not_found", NOT_FOUND, [], False, 0, ret, queries, timings_ms=timings)

    messages = build_messages(question, [h.record for h in ret.hits])
    problems: list[str] = []
    draft: str | None = None
    status: Literal["could_not_verify", "llm_error"] = "could_not_verify"
    t_llm = time.perf_counter()
    for attempt in (1, 2):
        try:
            draft = llm.chat_json(s.answer_model, messages, ANSWER_SCHEMA)
        except LLMError as e:
            status, problems = "llm_error", [str(e)]
            continue
        status = "could_not_verify"
        try:
            ans = Answer.model_validate_json(draft)
        except ValidationError as e:
            problems = [f"output does not match the schema: {e.errors()[0]['msg']}"]
        else:
            problems = [] if not ans.found else check_grounding(ans, ret.hits, question=question)
            if not problems:
                timings["llm"] = round((time.perf_counter() - t_llm) * 1000, 2)
                if not ans.found:
                    return Result(
                        "not_found", NOT_FOUND, [], False, attempt, ret, queries, [], draft, timings
                    )
                citations = list(dict.fromkeys(ans.citations))
                return Result(
                    "answered",
                    ans.answer,
                    citations,
                    True,
                    attempt,
                    ret,
                    queries,
                    [],
                    draft,
                    timings,
                )
        messages = [
            *messages,
            {"role": "assistant", "content": draft},
            {
                "role": "user",
                "content": "Your answer failed verification:\n- "
                + "\n- ".join(problems)
                + "\nAnswer again. Use only values copied from the receipts you cite.",
            },
        ]
    timings["llm"] = round((time.perf_counter() - t_llm) * 1000, 2)
    text = LLM_UNAVAILABLE if status == "llm_error" else COULD_NOT_VERIFY
    return Result(status, text, [], False, 2, ret, queries, problems, draft, timings)
