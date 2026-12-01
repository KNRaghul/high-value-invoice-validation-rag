"""Answer validation, grounding check, retry and fallbacks, with a scripted stand-in LLM.

These tests check our logic around the model; the real model is exercised in
tests/integration/test_answer_models.py.
"""

import json
from collections.abc import Sequence
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from invoice_rag.answer import (
    ANSWER_SCHEMA,
    COULD_NOT_VERIFY,
    LLM_UNAVAILABLE,
    NOT_FOUND,
    Answer,
    answer_question,
    build_messages,
    check_grounding,
    numbers,
    split_dates,
)
from invoice_rag.config import Settings
from invoice_rag.filters import Filters
from invoice_rag.llm import LLMError, Message
from invoice_rag.multiquery import Paraphrases
from invoice_rag.records import Record
from invoice_rag.retrieve import Hit, Retrieval


def rec(key: str, vendor: str, date: str, total: str, words: list[str]) -> Record:
    ent = {"company": vendor, "date": date, "address": "", "total": total}
    return Record.from_raw({"key": key, "split": "test", "entities": ent, "words": words})


H1 = rec("X100", "AIK HUAT HARDWARE", "14/03/2018", "1,007.50", ["PAINT 5L 80.00", "QTY 3"])
S1 = rec("X200", "SANYU STATIONERY SHOP", "15/01/2018", "220.00", ["A4 PAPER 45.00"])
HITS = [Hit(H1, 0.03), Hit(S1, 0.02)]


class FakeLLM:
    def __init__(self, *replies: str | Exception) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, list[Message], dict[str, Any]]] = []

    def chat_json(self, model: str, messages: list[Message], schema: dict[str, Any]) -> str:
        self.calls.append((model, messages, schema))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class FakeRetriever:
    def __init__(self, hits: list[Hit]) -> None:
        self.hits = hits
        self.calls: list[tuple[str, list[str]]] = []

    def retrieve(self, question: str, extra_queries: Sequence[str] = ()) -> Retrieval:
        self.calls.append((question, list(extra_queries)))
        return Retrieval(Filters(), None, len(self.hits), self.hits, {"dense": 1.0})


def reply(answer: str, citations: list[str], found: bool = True) -> str:
    return json.dumps({"answer": answer, "citations": citations, "found": found})


def grounded(answer: str, citations: list[str], found: bool = True) -> list[str]:
    return check_grounding(Answer(answer=answer, citations=citations, found=found), HITS)


S = Settings(_env_file=None)


# --- Grounding check ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "AIK HUAT HARDWARE charged MYR 1,007.50 on 2018-03-14.",
        "The total was 1007.50 and the paint cost RM80.00.",  # comma-free and RM-prefixed forms
        "You bought 3 items of paint on 14 March 2018.",  # 3 is in the OCR, date in words
        "Receipt X100 shows 1,007.50.",  # the record id is not a number to check
        "Two receipts: AIK HUAT HARDWARE.",  # no numbers at all
    ],
)
def test_grounded_answers_pass(text: str) -> None:
    assert grounded(text, ["X100"]) == []


@pytest.mark.parametrize(
    ("text", "citations", "problem"),
    [
        ("The total was 1,107.50.", ["X100"], "number 1107.5"),
        ("Paid on 2018-03-15.", ["X100"], "date 2018-03-15"),  # S1's date, but S1 not cited
        ("Paid on 2018-03-14.", ["X200"], "date 2018-03-14"),
        ("Paid on 31/02/2018.", ["X100"], "unparseable"),
        ("Together they cost 1,227.50.", ["X100", "X200"], "number 1227.5"),  # a sum
        ("Found it.", [], "no receipt is cited"),
        ("It cost 1,007.50.", ["X100", "X999"], "citation 'X999'"),
    ],
)
def test_ungrounded_answers_fail(text: str, citations: list[str], problem: str) -> None:
    problems = grounded(text, citations)
    assert any(problem in p for p in problems), problems


def test_count_of_cited_receipts_is_allowed() -> None:
    assert grounded("You have 2 receipts: 1,007.50 and 220.00.", ["X100", "X200"]) == []
    assert grounded("You have 2 receipts.", ["X100"]) != []  # 2 is not in H1 and 1 cited


def test_listing_totals_instead_of_summing_passes() -> None:
    text = "AIK HUAT HARDWARE: 1,007.50 on 2018-03-14; SANYU STATIONERY SHOP: 220.00 on 2018-01-15."
    assert grounded(text, ["X100", "X200"]) == []


def test_numbers_and_dates_helpers() -> None:
    assert numbers("RM1,007.50, 3 x 80.00 and 0.5.") == [1007.5, 3.0, 80.0, 0.5]
    dates, rest = split_dates("on 2018-03-14 and March 15, 2018 for 9.50")
    assert dates == ["2018-03-14", "2018-03-15"]
    assert numbers(rest) == [9.5]


@given(st.sampled_from(sorted({round(x, 2) for x in numbers(H1.serialise())})))
def test_any_number_from_the_cited_receipt_passes(x: float) -> None:
    assert grounded(f"It shows {x:.2f}.", ["X100"]) == []


@given(st.decimals(min_value=0, max_value=100000, places=2))
def test_numbers_not_in_the_receipt_fail(x: Any) -> None:
    pool = {round(v, 2) for v in numbers(H1.serialise())} | {1.0}
    problems = grounded(f"It shows {x}.", ["X100"])
    assert (problems == []) == (round(float(x), 2) in pool)


# --- answer_question flow ----------------------------------------------------------------


def test_empty_retrieval_never_calls_the_model() -> None:
    llm = FakeLLM()
    r = answer_question("paint from MR DIY", FakeRetriever([]), llm, S)
    assert (r.status, r.answer, r.citations, r.found, r.attempts) == (
        "not_found",
        NOT_FOUND,
        [],
        False,
        0,
    )
    assert llm.calls == []


def test_grounded_first_attempt() -> None:
    llm = FakeLLM(reply("The total was 1,007.50.", ["X100", "X100"]))
    r = answer_question("paint total?", FakeRetriever(HITS), llm, S)
    assert (r.status, r.citations, r.found, r.attempts) == ("answered", ["X100"], True, 1)
    model, messages, schema = llm.calls[0]
    assert (model, schema) == (S.answer_model, ANSWER_SCHEMA)
    assert messages == build_messages("paint total?", [H1, S1])
    assert "[receipt id=X100]" in messages[1]["content"]
    assert "Never add up" in messages[0]["content"]
    assert set(r.timings_ms) == {"multi_query", "retrieve", "llm"}


def test_retry_once_with_the_problems_then_accept() -> None:
    llm = FakeLLM(reply("The total was 1,107.50.", ["X100"]), reply("It was 1,007.50.", ["X100"]))
    r = answer_question("total?", FakeRetriever(HITS), llm, S)
    assert (r.status, r.attempts, r.answer) == ("answered", 2, "It was 1,007.50.")
    retry_messages = llm.calls[1][1]
    assert retry_messages[2] == {
        "role": "assistant",
        "content": reply("The total was 1,107.50.", ["X100"]),
    }
    assert "number 1107.5 does not appear" in retry_messages[3]["content"]


def test_two_failures_give_could_not_verify() -> None:
    bad = reply("The total was 1,107.50.", ["X100"])
    r = answer_question("total?", FakeRetriever(HITS), FakeLLM(bad, bad), S)
    assert (r.status, r.answer, r.citations, r.found, r.attempts) == (
        "could_not_verify",
        COULD_NOT_VERIFY,
        [],
        False,
        2,
    )
    assert r.draft == bad
    assert any("1107.5" in p for p in r.problems)


def test_invalid_json_is_retried() -> None:
    llm = FakeLLM('{"answer": "x"', reply("It was 220.00.", ["X200"]))
    r = answer_question("total?", FakeRetriever(HITS), llm, S)
    assert (r.status, r.attempts) == ("answered", 2)
    assert "does not match the schema" in llm.calls[1][1][3]["content"]


def test_schema_violation_twice() -> None:
    extra = json.dumps({"answer": "x", "citations": [], "found": True, "extra": 1})
    r = answer_question("q", FakeRetriever(HITS), FakeLLM("[]", extra), S)
    assert r.status == "could_not_verify"
    assert "schema" in r.problems[0]


def test_model_says_not_found() -> None:
    llm = FakeLLM(reply("There is no receipt over RM 5000.", [], found=False))
    r = answer_question("receipt over RM 5000?", FakeRetriever(HITS), llm, S)
    assert (r.status, r.answer, r.citations, r.found, r.attempts) == (
        "not_found",
        NOT_FOUND,
        [],
        False,
        1,
    )


def test_llm_error_then_success() -> None:
    llm = FakeLLM(LLMError("ReadTimeout"), reply("It was 220.00.", ["X200"]))
    r = answer_question("q", FakeRetriever(HITS), llm, S)
    assert (r.status, r.attempts) == ("answered", 2)
    assert llm.calls[0][1] == llm.calls[1][1]  # same prompt, no feedback after a transport error


def test_llm_error_twice() -> None:
    llm = FakeLLM(LLMError("ConnectError"), LLMError("ConnectError"))
    r = answer_question("q", FakeRetriever(HITS), llm, S)
    assert (r.status, r.answer, r.found, r.problems) == (
        "llm_error",
        LLM_UNAVAILABLE,
        False,
        ["ConnectError"],
    )


def test_multi_query_paraphrases_reach_the_retriever() -> None:
    s = Settings(_env_file=None, multi_query=True, n_queries=2)
    para = json.dumps({"queries": ["paint receipts", "Paint Receipts ", "hardware paint"]})
    llm = FakeLLM(para, reply("It was 1,007.50.", ["X100"]))
    retriever = FakeRetriever(HITS)
    r = answer_question("how much for paint?", retriever, llm, s)
    assert retriever.calls == [("how much for paint?", ["paint receipts", "hardware paint"])]
    assert r.queries == ["how much for paint?", "paint receipts", "hardware paint"]
    assert llm.calls[0][0] == s.rewrite_model
    assert llm.calls[0][2] == Paraphrases.model_json_schema()
    assert llm.calls[1][0] == s.answer_model


def test_multi_query_off_by_default() -> None:
    retriever = FakeRetriever(HITS)
    llm = FakeLLM(reply("It was 1,007.50.", ["X100"]))
    answer_question("q", retriever, llm, S)
    assert retriever.calls == [("q", [])]
    assert len(llm.calls) == 1


def test_unreachable_server_gives_llm_error() -> None:
    from invoice_rag.llm import make_client

    s = Settings(_env_file=None, llm_base_url="http://127.0.0.1:9", llm_timeout_s=2)
    llm = make_client(s)  # real HTTP client, nothing listening on port 9
    r = answer_question("q", FakeRetriever(HITS), llm, s)
    llm.close()
    assert (r.status, r.answer, r.attempts) == ("llm_error", LLM_UNAVAILABLE, 2)
    assert "ConnectError" in r.problems[0]


def test_numbers_echoed_from_the_question_pass() -> None:
    ans = Answer(answer="Over RM 100: AIK HUAT HARDWARE, 1,007.50.", citations=["X100"], found=True)
    assert check_grounding(ans, HITS, question="Which receipts were over RM 100?") == []
    assert check_grounding(ans, HITS) == ["number 100 does not appear in any cited receipt"]


def test_question_numbers_do_not_excuse_other_numbers() -> None:
    ans = Answer(answer="Over RM 100: it was 1,107.50.", citations=["X100"], found=True)
    problems = check_grounding(ans, HITS, question="Which receipts were over RM 100?")
    assert problems == ["number 1107.5 does not appear in any cited receipt"]


def test_question_numbers_do_not_excuse_wrong_dates() -> None:
    ans = Answer(answer="Paid on 2018-03-15.", citations=["X100"], found=True)
    problems = check_grounding(ans, HITS, question="What did I pay on 2018-03-15?")
    assert problems == ["date 2018-03-15 is not the date of a cited receipt"]


def test_answer_question_accepts_an_echoed_question_number() -> None:
    llm = FakeLLM(reply("Over RM 100: AIK HUAT HARDWARE, 1,007.50.", ["X100"]))
    r = answer_question("Which receipts were over RM 100?", FakeRetriever(HITS), llm, S)
    assert (r.status, r.attempts) == ("answered", 1)


def test_prompt_forbids_reasoning_in_the_answer() -> None:
    system = build_messages("q", [H1])[0]["content"]
    assert "Never write step-by-step" in system
    assert "reasoning" in system
