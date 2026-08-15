"""
embedding_service.py
--------------------
Generates text embeddings via the OpenRouter API, which exposes an
OpenAI-compatible /embeddings endpoint.  We use httpx (already a
project dependency) instead of the openai SDK so we avoid adding a
new package.
"""
import logging
from typing import List

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)

OPENROUTER_EMBEDDINGS_URL = "https://openrouter.ai/api/v1/embeddings"


class EmbeddingService:

    @staticmethod
    def embed_texts(texts: List[str]) -> List[List[float]]:
        """
        Embed a list of strings and return the corresponding float vectors.

        OpenRouter proxies the request to the underlying embedding model
        (default: text-embedding-3-small via OpenAI) and returns a standard
        OpenAI-compatible response.

        Args:
            texts: Non-empty list of strings to embed.

        Returns:
            A list of float vectors, one per input text, in the same order.

        Raises:
            ValueError: If the API key is not configured.
            httpx.HTTPStatusError: On a non-2xx response from the API.
        """
        if not settings.OPENROUTER_API_KEY:
            raise ValueError(
                "OPENROUTER_API_KEY is not set. "
                "Add it to your .env file before using the embedding service."
            )

        if not texts:
            return []

        headers = {
            "Authorization": f"Bearer {settings.OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": settings.OPENROUTER_EMBEDDING_MODEL,
            "input": texts,
        }

        with httpx.Client(timeout=60.0) as client:
            response = client.post(
                OPENROUTER_EMBEDDINGS_URL,
                headers=headers,
                json=payload,
            )
            response.raise_for_status()

        data = response.json()

        # OpenAI-compatible shape:  { "data": [{"embedding": [...], "index": 0}, ...] }
        # Sort by index to guarantee order matches the input list.
        items = sorted(data["data"], key=lambda d: d["index"])
        embeddings: list[list[float]] = []
        for item in items:
            vec = item.get("embedding")
            if not isinstance(vec, list) or not vec:
                raise ValueError(
                    f"EmbeddingService: API returned an invalid embedding for "
                    f"index {item.get('index')}: expected a non-empty list, "
                    f"got {type(vec).__name__!r}. Full item: {item}"
                )
            embeddings.append(vec)

        logger.info(
            f"EmbeddingService: embedded {len(texts)} text(s) using "
            f"model '{settings.OPENROUTER_EMBEDDING_MODEL}'."
        )

        return embeddings

    @staticmethod
    def embed_single(text: str) -> List[float]:
        """Convenience wrapper for embedding a single string."""
        return EmbeddingService.embed_texts([text])[0]
