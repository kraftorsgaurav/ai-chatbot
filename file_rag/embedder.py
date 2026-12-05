"""
Embed text chunks using OpenAI. Standalone; no dependency on rag_system.
"""
import logging
from typing import List, Any

logger = logging.getLogger(__name__)

# Default model used across file_rag only
EMBEDDING_MODEL = "text-embedding-3-small"


async def embed_texts(texts: List[str], openai_client: Any) -> List[List[float]]:
    """
    Embed a list of strings. Returns list of vectors.
    openai_client: AsyncOpenAI instance.
    """
    if not texts or not openai_client:
        return []

    try:
        response = await openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts,
        )
        return [item.embedding for item in response.data]
    except Exception as e:
        logger.warning(f"Embedding failed: {e}")
        return []


async def embed_query(query: str, openai_client: Any) -> List[float]:
    """Embed a single query string."""
    vectors = await embed_texts([query], openai_client)
    return vectors[0] if vectors else []
