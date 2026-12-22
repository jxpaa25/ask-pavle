"""The models, called through Vercel AI Gateway's OpenAI-compatible API."""

from collections.abc import Sequence
from typing import Protocol

import openai

GATEWAY_URL = "https://ai-gateway.vercel.sh/v1"
EMBED_BATCH = 100
"""Texts per embedding request. Chunks are short, so a batch stays far below the API's token limit."""
TIMEOUT_SECONDS = 30.0


class LLM(Protocol):
    @property
    def embed_model(self) -> str:
        """The embedding model's ID. Vectors from different models cannot be compared."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in the same order."""


class GatewayLLM:
    def __init__(
        self, api_key: str, *, embed_model: str, http: openai.DefaultHttpxClient | None = None
    ) -> None:
        self.embed_model = embed_model
        self._client = openai.OpenAI(
            api_key=api_key, base_url=GATEWAY_URL, timeout=TIMEOUT_SECONDS, http_client=http
        )

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            response = self._client.embeddings.create(
                model=self.embed_model,
                input=list(texts[start : start + EMBED_BATCH]),
                encoding_format="float",
            )
            vectors += [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
        return vectors
