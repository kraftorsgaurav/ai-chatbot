"""
Pipeline: process uploaded file -> index; get context for query.
Common across features; used by general.py (and later others). No dependency on rag_system.
"""
import os
import logging
from typing import Any, Dict, Optional
from uuid import uuid4


def build_query_with_attachment(
    query: str,
    attachment_context: Optional[str] = None,
    attachment_summary: Optional[str] = None,
) -> str:
    """Build the effective query string when attachment context/summary exist. Use in prompts."""
    if not attachment_context and not attachment_summary:
        return query
    parts = []
    if attachment_context and attachment_context.strip():
        parts.append(f"Attached document (relevant excerpts):\n{attachment_context.strip()}")
    if attachment_summary and attachment_summary.strip():
        parts.append(f"Document summary: {attachment_summary.strip()}")
    parts.append(f"User question: {query}")
    return "\n\n".join(parts)

from .file_reader import read_file, get_content_type
from .chunker import chunk_text, get_summary_fallback
from .embedder import embed_texts, embed_query
from .retriever import index_document, retrieve

logger = logging.getLogger(__name__)

# Max chars to process from a single file (avoid huge PDFs blowing memory)
MAX_TEXT_CHARS = 300_000
TOP_K_CHUNKS = 5


async def process_uploaded_file(
    file_path: str,
    filename: str,
    session_id: str,
    file_id: str,
    content_type: Optional[str] = None,
    openai_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Read file (PDF/image/docx/txt), chunk, embed, and index by (session_id, file_id).
    Returns {"file_id", "summary", "chunk_count", "source"}.
    """
    if not os.path.isfile(file_path):
        return {"file_id": file_id, "summary": "", "chunk_count": 0, "source": "unknown", "error": "File not found"}

    result = await read_file(file_path, filename, content_type, openai_client)
    text = (result.get("text") or "").strip()
    source = result.get("source", "unknown")

    if not text:
        index_document(session_id, file_id, [], "")
        return {"file_id": file_id, "summary": "", "chunk_count": 0, "source": source}

    # Single image: do not do RAG (no chunking, no embedding). Use vision description as summary only.
    if source == "image":
        index_document(session_id, file_id, [], text)
        logger.info(f"Processed image attachment (no RAG): {filename}")
        return {"file_id": file_id, "summary": text, "chunk_count": 0, "source": source}

    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS] + "\n\n[Content truncated.]"

    chunks = chunk_text(text, max_chunk_tokens=512, overlap_tokens=50)
    if not chunks:
        summary = get_summary_fallback(text)
        index_document(session_id, file_id, [], summary)
        return {"file_id": file_id, "summary": summary, "chunk_count": 0, "source": source}

    chunk_texts = [c["text"] for c in chunks]
    embeddings = await embed_texts(chunk_texts, openai_client) if openai_client else []

    chunks_with_emb = []
    for i, c in enumerate(chunks):
        emb = embeddings[i] if i < len(embeddings) else []
        chunks_with_emb.append({"text": c["text"], "index": c["index"], "embedding": emb})

    summary = get_summary_fallback(text)

    index_document(session_id, file_id, chunks_with_emb, summary)
    logger.info(f"Processed attachment: {filename}, {len(chunks_with_emb)} chunks")
    return {"file_id": file_id, "summary": summary, "chunk_count": len(chunks_with_emb), "source": source}


async def get_context_for_query(
    session_id: str,
    file_id: str,
    query: str,
    openai_client: Optional[Any] = None,
    top_k: int = TOP_K_CHUNKS,
) -> Dict[str, str]:
    """
    Retrieve relevant chunks and summary for (session_id, file_id) and user query.
    Returns {"context": str, "summary": str} to inject into prompt.
    """
    if not openai_client:
        return {"context": "", "summary": ""}

    query_embedding = await embed_query(query, openai_client)
    context, summary = retrieve(session_id, file_id, query_embedding, top_k=top_k)
    return {"context": context, "summary": summary}
