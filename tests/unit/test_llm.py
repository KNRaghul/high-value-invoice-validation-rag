"""HTTP contract of the two chat clients, checked against an in-process fake server.

These tests check what we send and how we read replies; real Ollama is exercised in
tests/integration/test_answer_models.py.
"""

import json
from typing import Any

import httpx
import pytest

from invoice_rag.config import Settings
from invoice_rag.llm import HEALTH_TIMEOUT_S, LLMError, OllamaClient, OpenAIClient, make_client

SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
MESSAGES = [{"role": "user", "content": "hi"}]


def server(reply: Any, status: int = 200, seen: list[dict[str, Any]] | None = None) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append({"path": request.url.path, "body": json.loads(request.content)})
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            return httpx.Response(status, text=reply)
        return httpx.Response(status, json=reply)

    return httpx.MockTransport(handler)


def settings(**kw: Any) -> Settings:
    return Settings(_env_file=None, llm_seed=7, llm_num_ctx=4096, llm_temperature=0.0, **kw)


def test_ollama_request_and_reply() -> None:
    seen: list[dict[str, Any]] = []
    llm = make_client(settings(), server({"message": {"content": '{"x": 1}'}}, seen=seen))
    assert isinstance(llm, OllamaClient)
    assert llm.chat_json("qwen3:4b", MESSAGES, SCHEMA) == '{"x": 1}'
    assert seen == [
        {
            "path": "/api/chat",
            "body": {
                "model": "qwen3:4b",
                "messages": MESSAGES,
                "stream": False,
                "think": False,
                "format": SCHEMA,
                "options": {"temperature": 0.0, "seed": 7, "num_ctx": 4096},
            },
        }
    ]


def test_openai_request_and_reply() -> None:
    seen: list[dict[str, Any]] = []
    reply = {"choices": [{"message": {"content": '{"x": 2}'}}]}
    llm = make_client(settings(llm_backend="openai"), server(reply, seen=seen))
    assert isinstance(llm, OpenAIClient)
    assert llm.chat_json("qwen3-4b", MESSAGES, SCHEMA) == '{"x": 2}'
    body = seen[0]["body"]
    assert seen[0]["path"] == "/v1/chat/completions"
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "response", "schema": SCHEMA, "strict": True},
    }
    assert (body["temperature"], body["seed"]) == (0.0, 7)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize("backend", ["ollama", "openai"])
@pytest.mark.parametrize(
    ("reply", "status", "match"),
    [
        ({"error": "model not found"}, 404, "404"),
        ("internal error", 500, "500"),
        ("not json", 200, "JSONDecodeError"),
        ({"unexpected": True}, 200, "unexpected"),
        ({"choices": []}, 200, "unexpected"),
        (httpx.ConnectError("refused"), 200, "ConnectError"),
        (httpx.ReadTimeout("slow"), 200, "ReadTimeout"),
    ],
)
def test_failures_raise_llm_error(backend: str, reply: Any, status: int, match: str) -> None:
    llm = make_client(settings(llm_backend=backend), server(reply, status))
    with pytest.raises(LLMError, match=match):
        llm.chat_json("m", MESSAGES, SCHEMA)
    llm.close()


def test_timeout_comes_from_settings() -> None:
    llm = make_client(settings(llm_timeout_s=3.5))
    assert llm._http.timeout.read == 3.5
    assert str(llm._http.base_url) == "http://localhost:11434"
    llm.close()


def test_ollama_models() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"path": request.url.path, "timeout": request.extensions["timeout"]})
        return httpx.Response(200, json={"models": [{"name": "qwen3:4b"}, {"name": "x:1b"}]})

    llm = make_client(settings(), httpx.MockTransport(handler))
    assert llm.models() == ["qwen3:4b", "x:1b"]
    assert seen[0]["path"] == "/api/tags"
    assert seen[0]["timeout"]["read"] == HEALTH_TIMEOUT_S  # short, not the 300 s answer timeout


def test_openai_models() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"path": request.url.path, "timeout": request.extensions["timeout"]})
        return httpx.Response(200, json={"data": [{"id": "Qwen/Qwen3-4B"}]})

    llm = make_client(settings(llm_backend="openai"), httpx.MockTransport(handler))
    assert llm.models() == ["Qwen/Qwen3-4B"]
    assert seen[0]["path"] == "/v1/models"
    assert seen[0]["timeout"]["read"] == HEALTH_TIMEOUT_S


@pytest.mark.parametrize("backend", ["ollama", "openai"])
@pytest.mark.parametrize(
    ("reply", "status", "match"),
    [
        ("down", 503, "503"),
        ({"weird": 1}, 200, "unexpected"),
        ("not json", 200, "JSONDecodeError"),
        (httpx.ConnectError("refused"), 200, "ConnectError"),
    ],
)
def test_models_failures(backend: str, reply: Any, status: int, match: str) -> None:
    llm = make_client(settings(llm_backend=backend), server(reply, status))
    with pytest.raises(LLMError, match=match):
        llm.models()
