"""
Chunk long text for RAG. No dependency on rag_system.
"""
import re
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

# Approximate chars per token for English
CHARS_PER_TOKEN = 4
DEFAULT_CHUNK_SIZE = 512
DEFAULT_OVERLAP = 50


def chunk_text(
    text: str,
    max_chunk_tokens: int = DEFAULT_CHUNK_SIZE,
    overlap_tokens: int = DEFAULT_OVERLAP,
) -> List[Dict[str, Any]]:
    """
    Split text into overlapping chunks by token-ish size (char-based).
    Returns list of {"text": str, "index": int}.
    """
    if not text or not text.strip():
        return []

    max_chars = max_chunk_tokens * CHARS_PER_TOKEN
    overlap_chars = overlap_tokens * CHARS_PER_TOKEN
    step = max(1, max_chars - overlap_chars)

    # Prefer splitting at paragraph or sentence boundaries
    chunks = []
    start = 0
    index = 0
    text = text.strip()

    while start < len(text):
        end = min(start + max_chars, len(text))
        slice_text = text[start:end]

        if end < len(text):
            # Try to break at newline or sentence end
            last_para = slice_text.rfind("\n\n")
            last_sent = max(
                slice_text.rfind(". "),
                slice_text.rfind("? "),
                slice_text.rfind("! "),
            )
            break_at = max(last_para, last_sent)
            if break_at > max_chars // 2:
                slice_text = slice_text[: break_at + 1].strip()
                end = start + break_at + 1
            else:
                slice_text = slice_text.strip()

        if slice_text:
            chunks.append({"text": slice_text, "index": index})
            index += 1

        start = end if end < len(text) else len(text)
        if start < len(text) and overlap_chars > 0:
            start = max(0, start - overlap_chars)

    return chunks


def get_summary_fallback(text: str, max_chars: int = 1500) -> str:
    """
    Simple extractive fallback: first N chars. Caller can replace with LLM summary later.
    """
    if not text or not text.strip():
        return ""
    t = text.strip()
    if len(t) <= max_chars:
        return t
    return t[:max_chars] + "..."
