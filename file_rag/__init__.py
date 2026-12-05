"""
Shared file + RAG for attachments (PDF, image, DOCX, TXT).
Used by general.py and can be reused by other features. Independent of rag_system (HR policy / Numera FAQ).
"""
from .file_reader import read_file, get_content_type
from .chunker import chunk_text, get_summary_fallback
from .embedder import embed_texts, embed_query
from .retriever import index_document, retrieve
from .pipeline import process_uploaded_file, get_context_for_query, build_query_with_attachment

__all__ = [
    "read_file",
    "get_content_type",
    "chunk_text",
    "get_summary_fallback",
    "embed_texts",
    "embed_query",
    "index_document",
    "retrieve",
    "process_uploaded_file",
    "get_context_for_query",
    "build_query_with_attachment",
]
