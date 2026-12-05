"""
In-memory retriever for attachment RAG. Keyed by (session_id, file_id).
No FAISS; no dependency on rag_system.
"""
import math
import logging
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger(__name__)

# In-memory store: (session_id, file_id) -> {"chunks": [{"text", "embedding"}], "summary": str}
_store: Dict[Tuple[str, str], Dict[str, Any]] = {}


def _cosine_sim(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def index_document(
    session_id: str,
    file_id: str,
    chunks: List[Dict[str, Any]],
    summary: str,
) -> None:
    """
    Store chunks (each must have "text" and "embedding") and summary for (session_id, file_id).
    """
    key = (session_id, file_id)
    _store[key] = {
        "chunks": chunks,
        "summary": summary,
    }
    logger.info(f"Indexed {len(chunks)} chunks for {key}")


def retrieve(
    session_id: str,
    file_id: str,
    query_embedding: List[float],
    top_k: int = 5,
) -> Tuple[str, str]:
    """
    Retrieve top-k chunk texts and summary for (session_id, file_id).
    Returns (context_string, summary_string).
    """
    key = (session_id, file_id)
    data = _store.get(key)
    if not data:
        return "", ""

    chunks = data.get("chunks") or []
    summary = data.get("summary") or ""

    if not chunks or not query_embedding:
        return "", summary

    # Score each chunk by cosine similarity
    scored = []
    for c in chunks:
        emb = c.get("embedding")
        if not emb:
            continue
        score = _cosine_sim(query_embedding, emb)
        scored.append((score, c.get("text", "")))

    scored.sort(key=lambda x: -x[0])
    top = scored[:top_k]
    context = "\n\n".join(t for _, t in top if t)

    return context, summary


def clear_session(session_id: str) -> None:
    """Remove all indexed data for a session (optional cleanup)."""
    to_remove = [k for k in _store if k[0] == session_id]
    for k in to_remove:
        del _store[k]
