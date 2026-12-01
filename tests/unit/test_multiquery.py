import json
from typing import Any

import pytest

from invoice_rag.llm import LLMError, Message
from invoice_rag.multiquery import Paraphrases, paraphrase


class FakeLLM:
    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.calls: list[tuple[str, list[Message], dict[str, Any]]] = []

    def chat_json(self, model: str, messages: list[Message], schema: dict[str, Any]) -> str:
        self.calls.append((model, messages, schema))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def queries(*qs: str) -> str:
    return json.dumps({"queries": list(qs)})


def test_request() -> None:
    llm = FakeLLM(queries("a"))
    paraphrase("How much for paint?", llm, "qwen3:1.7b", 3)
    model, messages, schema = llm.calls[0]
    assert model == "qwen3:1.7b"
    assert schema == Paraphrases.model_json_schema()
    assert "write 3 different search queries" in messages[0]["content"]
    assert messages[1] == {"role": "user", "content": "How much for paint?"}


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (
            queries("paint receipts", "hardware paint", "paint cost"),
            ["paint receipts", "hardware paint", "paint cost"],
        ),
        (queries("a", "A ", " a", "b"), ["a", "b"]),  # case/space-insensitive dedupe
        (queries("How much  for PAINT?", "b"), ["b"]),  # the original question is dropped
        (queries("a", "b", "c", "d", "e"), ["a", "b", "c"]),  # at most n
        (queries("", "  ", "x"), ["x"]),
        (queries(), []),
    ],
)
def test_dedupe_and_limit(reply: str, expected: list[str]) -> None:
    assert paraphrase("How much for paint?", FakeLLM(reply), "m", 3) == expected


@pytest.mark.parametrize(
    "reply", [LLMError("ConnectError"), "not json", json.dumps({"queries": "a"}), "{}"]
)
def test_failures_fall_back_to_no_paraphrases(
    reply: str | Exception, caplog: pytest.LogCaptureFixture
) -> None:
    assert paraphrase("q", FakeLLM(reply), "m", 3) == []
    assert "using the original question only" in caplog.text
