"""07 · embeddings — turn text into vectors using Jina.

Jina uses a plain API key (JINA_API_KEY), not GCP's ADC-based auth — a
deliberate multi-vendor choice.
"""

from collections import OrderedDict
from functools import lru_cache
from threading import Lock

from langchain_community.embeddings import JinaEmbeddings

from hr_assistant import config


class _CachedJinaEmbeddings(JinaEmbeddings):
    """JinaEmbeddings with a small thread-safe LRU cache on embed_query().

    Avoids calling the Jina REST API twice for the same question when
    SemanticCache.lookup() misses and Qdrant retrieval runs immediately after.
    """

    def __init__(self, *args, cache_size: int = 128, **kwargs):
        super().__init__(*args, **kwargs)
        self._query_cache_size = cache_size
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_lock = Lock()

    def embed_query(self, text: str) -> list[float]:
        with self._cache_lock:
            cached = self._query_cache.get(text)
            if cached is not None:
                self._query_cache.move_to_end(text)
                return cached

        vec = super().embed_query(text)

        with self._cache_lock:
            self._query_cache[text] = vec
            if len(self._query_cache) > self._query_cache_size:
                self._query_cache.popitem(last=False)
        return vec


@lru_cache(maxsize=1)
def get_embeddings_model():
    """Return a shared Jina embeddings model. Reads JINA_API_KEY from the environment."""
    return _CachedJinaEmbeddings(
        jina_api_key=config.JINA_API_KEY,
        model_name=config.EMBEDDING_MODEL_NAME,
    )
