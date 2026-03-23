"""Embedding generation using sentence-transformers."""

import logging
from typing import List
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from config import Config

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Service for generating text embeddings."""
    
    _instance = None
    _model = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._model is None:
            logger.info(f"Loading embedding model: {Config.EMBEDDING_MODEL}")
            self._model = SentenceTransformer(Config.EMBEDDING_MODEL)
            logger.info("Embedding model loaded successfully")
    
    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        embedding = self._model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        embeddings = self._model.encode(texts, convert_to_numpy=True)
        return embeddings.tolist()
    
    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        return self._model.get_sentence_embedding_dimension()


@lru_cache(maxsize=Config.MAX_CACHE_SIZE)
def get_cached_embedding(text: str) -> tuple:
    """Get cached embedding for a text (returns tuple for hashability)."""
    service = EmbeddingService()
    return tuple(service.embed(text))


def get_embedding(text: str, use_cache: bool = True) -> List[float]:
    """Get embedding for text, optionally using cache."""
    if use_cache and Config.CACHE_ENABLED:
        return list(get_cached_embedding(text))
    service = EmbeddingService()
    return service.embed(text)
