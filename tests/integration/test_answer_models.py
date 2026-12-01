"""Grounded answering end to end: real embedder, real reranker, real Ollama (qwen3:4b/1.7b).

Needs a running Ollama with both models pulled. Run with: pytest -m integration
"""

from collections.abc import Iterator
from contextlib import closing
from typing import Any

import pytest

from invoice_rag import index, store
from invoice_rag.answer import NOT_FOUND, Answer, answer_question
from invoice_rag.config import Settings
from invoice_rag.embed import Embedder
from invoice_rag.llm import OllamaClient, OpenAIClient, make_client
from invoice_rag.multiquery import paraphrase
from invoice_rag.records import Record
from invoice_rag.retrieve import Reranker, Retriever

pytestmark = pytest.mark.integration
S = Settings(_env_file=None)


def raw(key: str, vendor: str, date: str, total: str, words: list[str]) -> dict[str, Any]:
    ent = {"company": vendor, "date": date, "address": "", "total": total}
    return {"key": key, "split": "test", "entities": ent, "words": [vendor, *words]}


ROWS = [
    raw("H1", "AIK HUAT HARDWARE", "12/03/2018", "310.00", ["DULUX PAINT 5L 250.00", "SCREWS"]),
    raw("H2", "WAHIN HARDWARE SDN BHD", "02/04/2018", "280.00", ["CEMENT 50KG", "PVC PIPE"]),
    raw("S1", "SANYU STATIONERY SHOP", "15/01/2018", "220.00", ["A4 PAPER 10 REAMS", "INK"]),
    raw("R1", "RESTORAN WAN SHENG", "20/03/2018", "180.00", ["NASI LEMAK X20", "TEH TARIK"]),
    raw("P1", "AA PHARMACY", "05/05/2018", "160.00", ["PANADOL", "VITAMIN C"]),
    raw("L1", "MR D.I.Y. (M) SDN BHD", "12/03/2018", "9.00", ["DULUX PAINT 1L"]),
    raw("L2", "MR D.I.Y. (M) SDN BHD", "13/03/2018", "8.00", ["SCREWS"]),
    raw("L3", "99 SPEED MART S/B", "14/03/2018", "7.00", ["NASI"]),
    raw("L4", "99 SPEED MART S/B", "15/03/2018", "6.00", ["INK"]),
    raw("L5", "99 SPEED MART S/B", "16/03/2018", "5.00", ["PAPER"]),
]


@pytest.fixture(scope="module")
def retriever(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Retriever]:
    tmp = tmp_path_factory.mktemp("answer")
    embedder = Embedder.from_settings(S)
    conn = store.connect(tmp / "db.sqlite")
    store.upsert_records(conn, [Record.from_raw(r) for r in ROWS])
    store.mark_high_value(conn, 50)  # H1, H2, S1, R1, P1
    index.sync(conn, tmp / "q", embedder)
    with closing(index.open_qdrant(tmp / "q")) as client:
        yield Retriever(S, conn, client, embedder, Reranker.from_settings(S))
    conn.close()


@pytest.fixture(scope="module")
def llm() -> Iterator[OllamaClient | OpenAIClient]:
    with closing(make_client(S)) as c:
        yield c


def test_answer_is_grounded_and_cited(retriever: Retriever, llm: OllamaClient) -> None:
    r = answer_question("How much did I pay at AIK HUAT HARDWARE?", retriever, llm, S)
    assert (r.status, r.found) == ("answered", True), (r.problems, r.draft)
    assert "H1" in r.citations
    assert "310.00" in r.answer or "310" in r.answer
    assert r.timings_ms["llm"] > 0


def test_answer_is_deterministic(retriever: Retriever, llm: OllamaClient) -> None:
    q = "What did I buy at SANYU STATIONERY SHOP and on which date?"
    a = answer_question(q, retriever, llm, S)
    b = answer_question(q, retriever, llm, S)
    assert (a.status, a.answer, a.citations) == (b.status, b.answer, b.citations)


def test_below_threshold_vendor_is_not_found(retriever: Retriever, llm: OllamaClient) -> None:
    r = answer_question("How much did I spend on paint at MR DIY?", retriever, llm, S)
    assert (r.status, r.answer, r.attempts, r.citations) == ("not_found", NOT_FOUND, 0, [])


def test_question_the_receipts_cannot_answer(retriever: Retriever, llm: OllamaClient) -> None:
    r = answer_question("What was my electricity bill for June 2019?", retriever, llm, S)
    assert r.status in ("not_found", "could_not_verify"), (r.answer, r.draft)
    assert (r.found, r.citations) == (False, [])


def test_multi_receipt_answer_lists_totals(retriever: Retriever, llm: OllamaClient) -> None:
    r = answer_question("List my hardware store receipts and their totals.", retriever, llm, S)
    assert r.status == "answered", (r.problems, r.draft)
    assert {"H1", "H2"} <= set(r.citations)


def test_openai_compatible_backend(retriever: Retriever) -> None:
    s = Settings(_env_file=None, llm_backend="openai")  # Ollama's own /v1 endpoint
    with closing(make_client(s)) as client:
        assert isinstance(client, OpenAIClient)
        raw = client.chat_json(
            s.answer_model,
            [{"role": "user", "content": "Reply with answer 'ok', no citations, found false."}],
            Answer.model_json_schema(),
        )
    ans = Answer.model_validate_json(raw)
    assert ans.found is False


def test_multi_query_with_real_rewriter(retriever: Retriever, llm: OllamaClient) -> None:
    q = "How much did I spend on paint?"
    out = paraphrase(q, llm, S.rewrite_model, 3)
    assert 1 <= len(out) <= 3
    assert len({p.casefold() for p in out}) == len(out)
    s = Settings(_env_file=None, multi_query=True)
    r = answer_question(q, retriever, llm, s)
    assert len(r.queries) >= 2 and r.queries[0] == q
    assert r.status == "answered", (r.problems, r.draft)
    assert "H1" in r.citations
