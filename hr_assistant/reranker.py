"""10 · reranker — re-rank retrieved candidates with a cross-encoder.

Supports:
  - "local" (default): FastEmbed ONNX cross-encoder on CPU (~50-100ms, zero
    network round-trip), with sigmoid normalization to [0, 1].
  - "jina": Jina Rerank REST API via a pooled requests.Session().
"""

import math
from functools import lru_cache

import requests

from hr_assistant import config

JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"

# Reuse a single Session across calls so TCP/TLS connections stay pooled.
_session = requests.Session()
_session.headers.update({"Content-Type": "application/json"})


@lru_cache(maxsize=1)
def _local_cross_encoder():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=config.LOCAL_RERANKER_MODEL_NAME)


def preload_reranker() -> None:
    """Warm up the local ONNX cross-encoder at startup so Q1 pays no load cost."""
    if config.RERANKER_PROVIDER == "local":
        _local_cross_encoder()


def _rerank_local(query: str, candidates: list, top_n: int) -> list[tuple]:
    model = _local_cross_encoder()
    docs = [c.page_content for c in candidates]
    raw_scores = list(model.rerank(query, docs))
    scored = []
    for doc, raw in zip(candidates, raw_scores):
        # Map raw logit -> (0, 1) so RELEVANCE_THRESHOLD (0.35) works uniformly.
        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(raw)))))
        scored.append((doc, prob))
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_n]


def _rerank_jina(query: str, candidates: list, top_n: int) -> list[tuple]:
    response = _session.post(
        JINA_RERANK_URL,
        headers={"Authorization": f"Bearer {config.JINA_API_KEY}"},
        json={
            "model": config.RERANKER_MODEL_NAME,
            "query": query,
            "top_n": top_n,
            "documents": [c.page_content for c in candidates],
            "return_documents": False,
        },
        timeout=30,
    )
    response.raise_for_status()

    # results are ranked, each with an "index" back into the original list
    ranked = response.json()["results"]
    return [(candidates[r["index"]], r["relevance_score"]) for r in ranked]


def rerank_with_scores(query: str, candidates: list, top_n: int = config.TOP_K_RESULTS) -> list[tuple]:
    """Re-rank candidates, returning (Document, relevance_score) pairs."""
    if not candidates:
        return []

    if config.RERANKER_PROVIDER == "local":
        return _rerank_local(query, candidates, top_n)
    return _rerank_jina(query, candidates, top_n)


def rerank(query: str,
    candidates: list,
    top_n: int = config.TOP_K_RESULTS) -> list:
    """Just the re-ordered Documents, no scores. Thin wrapper around
    rerank_with_scores()."""
    return [doc for doc, _score in rerank_with_scores(query, candidates, top_n)]
