"""The models, called through Vercel AI Gateway's OpenAI-compatible API."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import openai

GATEWAY_URL = "https://ai-gateway.vercel.sh/v1"
EMBED_BATCH = 100
"""Texts per embedding request. Chunks are short, so a batch stays far below the API's token limit."""
TIMEOUT_SECONDS = 10.0
"""A call normally takes one or two seconds. One that hangs is dropped and retried while a visitor waits."""


@dataclass(frozen=True)
class Usage:
    tokens_in: int = 0
    tokens_out: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.tokens_in + other.tokens_in, self.tokens_out + other.tokens_out)


class LLM(Protocol):
    @property
    def embed_model(self) -> str:
        """The embedding model's ID. Vectors from different models cannot be compared."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in the same order."""

    def complete_json(
        self, system: str, user: str, *, schema: dict[str, Any], max_tokens: int
    ) -> tuple[dict[str, Any] | None, Usage]:
        """The model's reply as an object that follows `schema`, or None if it is not usable JSON."""


def parse_json_object(text: str | None) -> dict[str, Any] | None:
    try:
        value = json.loads(text or "")
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


class GatewayLLM:
    def __init__(
        self,
        api_key: str,
        *,
        chat_model: str,
        embed_model: str,
        http: openai.DefaultHttpxClient | None = None,
    ) -> None:
        self.chat_model = chat_model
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

    def complete_json(
        self, system: str, user: str, *, schema: dict[str, Any], max_tokens: int
    ) -> tuple[dict[str, Any] | None, Usage]:
        response = self._client.chat.completions.create(
            model=self.chat_model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_tokens,
            # Reasoning tokens count towards max_tokens and could cut the reply short.
            reasoning_effort="none",
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "reply", "schema": schema, "strict": True},
            },
        )
        usage = response.usage
        used = Usage(usage.prompt_tokens, usage.completion_tokens) if usage else Usage()
        return parse_json_object(response.choices[0].message.content if response.choices else None), used
