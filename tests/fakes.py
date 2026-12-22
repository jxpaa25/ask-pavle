"""Stand-ins for the model, so no test calls a real one or costs anything."""

import hashlib
from collections.abc import Sequence

from ask_pavle.store import DIMS


class FakeLLM:
    """Embeds a text as a one-hot vector picked by its hash, and records every text it was given."""

    embed_model = "test-embed"

    def __init__(self, dims: int = DIMS) -> None:
        self.dims = dims
        self.embedded: list[str] = []

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.embedded += texts
        vectors = []
        for text in texts:
            vector = [0.0] * self.dims
            vector[int(hashlib.sha256(text.encode()).hexdigest(), 16) % self.dims] = 1.0
            vectors.append(vector)
        return vectors
