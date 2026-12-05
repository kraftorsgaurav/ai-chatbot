"""
Shared file reader: extract text from PDF, image (via vision), DOCX, TXT, CSV.
Used by attachment+RAG pipeline; does not depend on rag_system.
"""
import os
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
def _read_pdf(file_path: str) -> str:
    """Extract text from PDF using PyPDF2. Fallback to pdfplumber if available."""
    text_parts = []
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(file_path)
        for page in reader.pages:
            t = page.extract_text()
            if t and t.strip():
                text_parts.append(t.strip())
    except Exception as e:
        logger.warning(f"PyPDF2 failed for {file_path}: {e}")
        try:
            import pdfplumber
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    t = page.extract_text()
                    if t and t.strip():
                        text_parts.append(t.strip())
        except Exception as e2:
            logger.warning(f"pdfplumber failed for {file_path}: {e2}")
            return ""
    return "\n\n".join(text_parts) if text_parts else ""


# ---------------------------------------------------------------------------
# Image (vision description) - async, needs OpenAI client
# ---------------------------------------------------------------------------
async def _read_image_with_vision(file_path: str, openai_client: Any) -> str:
    """Get a text description of the image using GPT-4 Vision. Used as 'content' for RAG."""
    import base64
    if not openai_client:
        logger.warning("No OpenAI client provided for image description")
        return ""
    try:
        with open(file_path, "rb") as f:
            image_base64 = base64.b64encode(f.read()).decode("utf-8")
        response = await openai_client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Describe this image in detail so that a user can ask questions about its content later. Include text, numbers, layout, and key visual elements."
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
                        }
                    ]
                }
            ],
            max_tokens=800
        )
        return (response.choices[0].message.content or "").strip()
    except Exception as e:
        logger.warning(f"Vision description failed for {file_path}: {e}")
        return ""


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------
def _read_docx(file_path: str) -> str:
    """Extract text from DOCX using python-docx."""
    try:
        from docx import Document
        doc = Document(file_path)
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except Exception as e:
        logger.warning(f"DOCX read failed for {file_path}: {e}")
        return ""


# ---------------------------------------------------------------------------
# TXT / CSV
# ---------------------------------------------------------------------------
def _read_text_or_csv(file_path: str, max_chars: int = 500_000) -> str:
    """Read plain text or CSV as single string. Truncate if too long."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
        if len(content) > max_chars:
            content = content[:max_chars] + "\n\n[Content truncated due to length.]"
        return content
    except Exception as e:
        logger.warning(f"Text/CSV read failed for {file_path}: {e}")
        return ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def get_content_type(filename: str, content_type: Optional[str] = None) -> str:
    """Return one of: pdf, image, docx, txt."""
    ext = (os.path.splitext(filename or "")[1] or "").lower()
    if ext == ".pdf":
        return "pdf"
    if ext in (".docx", ".doc"):
        return "docx"
    if ext in (".txt", ".csv"):
        return "txt"
    if content_type and content_type.startswith("image/"):
        return "image"
    if ext in (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"):
        return "image"
    return "txt"


async def read_file(
    file_path: str,
    filename: str,
    content_type: Optional[str] = None,
    openai_client: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Read file and return extracted text (or image description).
    Returns: {"text": str, "source": "pdf"|"image"|"docx"|"txt", "filename": str}
    """
    if not os.path.isfile(file_path):
        return {"text": "", "source": "unknown", "filename": filename}

    source = get_content_type(filename, content_type)

    if source == "pdf":
        text = _read_pdf(file_path)
    elif source == "image":
        text = await _read_image_with_vision(file_path, openai_client)
    elif source == "docx":
        text = _read_docx(file_path)
    else:
        text = _read_text_or_csv(file_path)

    return {"text": text, "source": source, "filename": filename}
