"""Chat clients that return JSON constrained by a schema. The backend is chosen by config.

- ``ollama``: native ``/api/chat`` with ``format=<JSON schema>``, ``think: false``.
- ``openai``: any OpenAI-compatible ``/v1/chat/completions`` server (vLLM, or Ollama's own
  ``/v1``) with ``response_format={"type": "json_schema", ...}``. Qwen3 thinking is switched off
  with ``chat_template_kwargs={"enable_thinking": false}``, which vLLM reads.

Both send temperature and seed from config. Transport errors, HTTP errors and malformed
responses all raise ``LLMError``. ``models()`` lists the server's models with a short timeout, for
health checks.
"""

from typing import Any, Protocol

import httpx

from invoice_rag.config import Settings

Message = dict[str, str]
HEALTH_TIMEOUT_S = 3.0


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    def chat_json(self, model: str, messages: list[Message], schema: dict[str, Any]) -> str: ...


class ServesModels(LLMClient, Protocol):
    def models(self) -> list[str]: ...

    def close(self) -> None: ...


class _HTTPClient:
    path: str

    def __init__(
        self,
        base_url: str,
        temperature: float,
        timeout_s: float,
        seed: int,
        num_ctx: int,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.temperature, self.seed, self.num_ctx = temperature, seed, num_ctx
        self._http = httpx.Client(base_url=base_url, timeout=timeout_s, transport=transport)

    def close(self) -> None:
        self._http.close()

    def _post(self, body: dict[str, Any]) -> Any:
        try:
            resp = self._http.post(self.path, json=body)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as e:
            raise LLMError(f"{e.response.status_code} from {self.path}: {e.response.text}") from e
        except (httpx.HTTPError, ValueError) as e:
            raise LLMError(f"{type(e).__name__} calling {self.path}: {e}") from e

    def _get(self, path: str) -> Any:
        try:
            resp = self._http.get(path, timeout=HEALTH_TIMEOUT_S)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as e:
            raise LLMError(f"{e.response.status_code} from {path}") from e
        except (httpx.HTTPError, ValueError) as e:
            raise LLMError(f"{type(e).__name__} calling {path}: {e}") from e


class OllamaClient(_HTTPClient):
    path = "/api/chat"

    def chat_json(self, model: str, messages: list[Message], schema: dict[str, Any]) -> str:
        data = self._post(
            {
                "model": model,
                "messages": messages,
                "stream": False,
                "think": False,
                "format": schema,
                "options": {
                    "temperature": self.temperature,
                    "seed": self.seed,
                    "num_ctx": self.num_ctx,
                },
            }
        )
        try:
            return str(data["message"]["content"])
        except (KeyError, TypeError) as e:
            raise LLMError(f"unexpected Ollama response: {data!r}") from e

    def models(self) -> list[str]:
        data = self._get("/api/tags")
        try:
            return [str(m["name"]) for m in data["models"]]
        except (KeyError, TypeError) as e:
            raise LLMError(f"unexpected Ollama /api/tags response: {data!r}") from e


class OpenAIClient(_HTTPClient):
    path = "/v1/chat/completions"

    def chat_json(self, model: str, messages: list[Message], schema: dict[str, Any]) -> str:
        data = self._post(
            {
                "model": model,
                "messages": messages,
                "temperature": self.temperature,
                "seed": self.seed,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "response", "schema": schema, "strict": True},
                },
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        try:
            return str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected OpenAI-compatible response: {data!r}") from e

    def models(self) -> list[str]:
        data = self._get("/v1/models")
        try:
            return [str(m["id"]) for m in data["data"]]
        except (KeyError, TypeError) as e:
            raise LLMError(f"unexpected /v1/models response: {data!r}") from e


def make_client(
    s: Settings, transport: httpx.BaseTransport | None = None
) -> OllamaClient | OpenAIClient:
    cls = OllamaClient if s.llm_backend == "ollama" else OpenAIClient
    return cls(
        s.llm_base_url, s.llm_temperature, s.llm_timeout_s, s.llm_seed, s.llm_num_ctx, transport
    )
