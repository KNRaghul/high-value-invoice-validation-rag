"""Qwen3-Embedding wrapper. One model + revision embeds both documents and queries.

Queries get the model's own ``query`` instruction prompt; documents get no prompt.
Every vector is L2-normalised.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

from invoice_rag.config import Settings


class Embedder:
    def __init__(
        self, model_name: str, revision: str, max_seq_length: int = 512, batch_size: int = 16
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_name, revision=revision, device="cpu")
        self._model.max_seq_length = max_seq_length
        if "query" not in self._model.prompts or self._model.default_prompt_name is not None:
            raise ValueError(f"{model_name} must define a 'query' prompt and no default prompt")
        dim = self._model.get_embedding_dimension()
        if dim is None:
            raise ValueError(f"{model_name} does not report an embedding dimension")
        self.dim: int = dim

    @classmethod
    def from_settings(cls, s: Settings) -> "Embedder":
        return cls(s.embed_model, s.embed_revision, s.embed_max_seq_length, s.embed_batch_size)

    @property
    def query_prompt(self) -> str:
        return self._model.prompts["query"]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True
        )
        return np.asarray(vecs, dtype=np.float32).tolist()  # type: ignore[no-any-return]

    def embed_query(self, text: str) -> list[float]:
        vecs = self._model.encode(
            [text], prompt_name="query", normalize_embeddings=True, convert_to_numpy=True
        )
        return np.asarray(vecs, dtype=np.float32)[0].tolist()  # type: ignore[no-any-return]
