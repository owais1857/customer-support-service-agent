import asyncio
from functools import lru_cache

from fastembed import TextEmbedding


class LocalEmbedder:
    """Lightweight local CPU ONNX embedder using BAAI/bge-small-en-v1.5 (384-d)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self._model: TextEmbedding | None = None

    def _get_model(self) -> TextEmbedding:
        if self._model is None:
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_passages_sync(self, texts: list[str]) -> list[list[float]]:
        """Embed document passages using BGE passage mode."""
        if not texts:
            return []
        model = self._get_model()
        return [vec.tolist() for vec in model.passage_embed(texts)]

    def embed_query_sync(self, query: str) -> list[float]:
        """Embed a search query using BGE asymmetric query prefix mode."""
        model = self._get_model()
        return next(model.query_embed([query])).tolist()

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_passages_sync, texts)

    async def embed_query(self, query: str) -> list[float]:
        return await asyncio.to_thread(self.embed_query_sync, query)


@lru_cache(maxsize=2)
def get_embedder(model_name: str = "BAAI/bge-small-en-v1.5") -> LocalEmbedder:
    """Reuse one loaded ONNX model per process (~150-300 MB RAM)."""
    return LocalEmbedder(model_name=model_name)