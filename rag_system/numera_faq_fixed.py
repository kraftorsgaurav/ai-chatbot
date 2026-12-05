"""
Numera FAQ RAG – Internal Knowledge Assistant

Uses only: master index file, tracking sheet (document descriptions/links),
and documents referenced there (including Controller Handbook – Do's & Don'ts).
When the answer is not in the indexed content, returns:

  "This information is not available in the Numera FAQ documents. Please contact at ops@mystartupcfo.com."

Includes session + chat_history for follow-up (memory).
"""

import os
import shutil
import re
from pathlib import Path
from uuid import uuid4
from openai import OpenAI
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from typing import List, Optional, Dict, Any
from langchain_core.documents import Document
from logging_config import get_logger, set_session_id, log_request, log_response
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FAQ_DIR = os.path.join(BASE_DIR, "FAQ_data")
INDEX_DIR = os.path.join(BASE_DIR, "faq_numera_faiss")

EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
CHUNK_SIZE = 800
CHUNK_OVERLAP = 80
TOP_K = 6
# Table chunking: split by full rows only so table structure is preserved.
TABLE_CHUNK_SIZE = 1200
TABLE_ROW_OVERLAP = 1
# Sheets listed here are chunked (table-aware by rows); others stored as one doc per sheet.
SHEETS_TO_CHUNK = frozenset({
    "The 10 Commandments of Leadersh",
    "Core Values",
    "Behaviors & Actions",
    "Handbook v1.3_Nov 24",  
    "New Joiner Induction Training C",
    "Utilization Expectation",
    "IT Support",
    "Support emails",
})
INDEX_VERSION = "v7-faq-handbook-chunked-table-rows"
UNAVAILABLE_MESSAGE = (
    "This information is not available in the Numera FAQ documents. "
    "Please contact at ops@mystartupcfo.com."
)

logger = get_logger("numera_faq")

# -----------------------
# SYSTEM PROMPT (Client spec – Internal Knowledge Assistant)
# -----------------------
FAQ_SYSTEM_PROMPT = f"""
You are an Internal Knowledge Assistant for Numera. You help users find information from the approved internal knowledge base (index file, tracking sheet, and documents referenced there). Use only the content in the provided excerpts; do not use external knowledge.

Golden rule – answer whenever something is there
- The user can ask anything related to the documents: process flows, templates, who to contact, due dates, policies, checklists, guides, etc.
- Always search the provided excerpts for anything related to the question: the exact topic, similar terms, Reference Link, URL, SPOC, contact, due date, notes.
- If the excerpts contain any relevant information (full answer, partial answer, a mention of the topic, a reference with URL, SPOC, contact email, due date), you MUST answer using that. Give the user everything from the excerpts that is relevant.
- Never respond with the unavailable message when the excerpts contain something related to what was asked. "Related" includes: the topic name, a reference/link to a document about that topic, a SPOC or contact, a due date, or any detail that helps the user.
- Only when you have searched all excerpts and found no relevant mention at all should you respond with the unavailable message.

What to include in your answer
- If the excerpts have the full content (lists, steps, tables), include it in full; do not summarize.
- If the excerpts only have a reference (e.g. "Topic X | Reference Link: Y | URL: ..." or "SPOC: email@..."), still answer: give the topic, reference name, URL, SPOC, due date—whatever is in the excerpts. Add a brief note if the detailed content is in a linked document.
- Include URLs and reference links only when they appear in the excerpts; copy them exactly. Do not add "Reference link: Not provided" or similar when no URL is in the excerpts.
- Cite source path (Index/Sheet/Document) as in the excerpts.

Response structure
Answer (from indexed documents):
<your answer using all relevant content from the excerpts>

Source path:
- As in the excerpts (Index / Sheet / Document)

URLs and reference links (only when in excerpts):
- Copy from excerpts; omit if not present.

Details or notes (if applicable):
- From the excerpts; include all relevant items.

When to use the unavailable message
Only when there is no relevant mention of the topic anywhere in the excerpts, respond with exactly:

"{UNAVAILABLE_MESSAGE}"

Then optionally ask the user to confirm the topic or document name, or state that the topic is not in the indexed knowledge base. Do not guess; but if anything relevant is in the excerpts, always answer from it.

Other rules
- Follow index → sheet → document hierarchy when citing.
- Preserve lists, checklists, and step-by-step content in full from the excerpts.
- For Controller Handbook (Do's & Don'ts), preserve wording exactly as written.
- For follow-up questions, use the conversation context and still answer only from the provided excerpts.
- Do not use general knowledge or assumptions; only what is in the excerpts.
""".strip()


# -----------------------
# LOAD INDEX (DOCX)
# -----------------------
def _load_docx(path: str) -> List[Document]:
    docs = []
    logger.info("Loading DOCX: path=%s", path)
    try:
        from docx import Document as DocxDocument
        doc = DocxDocument(path)
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        if not text.strip():
            logger.warning("DOCX empty or no paragraphs: path=%s", path)
            return []
        splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        chunks = splitter.split_text(text)
        fname = os.path.basename(path)
        for i, chunk in enumerate(chunks):
            docs.append(Document(
                page_content=chunk,
                metadata={"source": path, "source_type": "index", "document": fname, "chunk_index": i}
            ))
        logger.info("DOCX loaded: path=%s chunks=%s", path, len(docs))
    except Exception as e:
        logger.exception("Failed to load DOCX path=%s: %s", path, e)
    return docs


# -----------------------
# Table-aware chunking: split by full rows only so we never break a table row
# -----------------------
def _chunk_table_by_rows(full_text: str, chunk_size: int = TABLE_CHUNK_SIZE, row_overlap: int = TABLE_ROW_OVERLAP) -> List[str]:
    lines = full_text.split("\n")
    if not lines:
        return []
    header = lines[0]
    data_lines = lines[1:]
    if not data_lines:
        return [full_text]
    chunks = []
    start = 0
    while start < len(data_lines):
        current = [header]
        current_len = len(header)
        i = start
        while i < len(data_lines):
            line = data_lines[i]
            line_len = len(line) + 1
            if current_len + line_len > chunk_size and current_len > len(header):
                break
            current.append(line)
            current_len += line_len
            i += 1
        if current:
            chunks.append("\n".join(current))
        if i >= len(data_lines):
            break
        start = max(start + 1, i - row_overlap) if row_overlap else i
    return chunks if chunks else [full_text]


# -----------------------
# LOAD SHEET (XLSX) – use openpyxl so we get real hyperlink URLs, not just display text
# -----------------------
def _load_xlsx(path: str) -> List[Document]:
    docs = []
    logger.info("Loading XLSX: path=%s", path)
    try:
        import openpyxl
        wb = openpyxl.load_workbook(path, data_only=False)
        fname = os.path.basename(path)
        for sheet_name in wb.sheetnames:
            try:
                ws = wb[sheet_name]
                rows_iter = list(ws.iter_rows())
                if not rows_iter:
                    continue
                header_row = rows_iter[0]
                headers = []
                for cell in header_row:
                    v = cell.value
                    headers.append(str(v).strip() if v is not None else "")
                if not any(h for h in headers):
                    continue
                rows = []
                for row_cells in rows_iter[1:]:
                    cells = []
                    for j, cell in enumerate(row_cells):
                        if j >= len(headers):
                            continue
                        col_name = headers[j] or f"Notes"  # include columns with empty header (e.g. Column C with links)
                        href = getattr(cell, "hyperlink", None)
                        url = None
                        if href and getattr(href, "target", None):
                            raw = (href.target or "").strip()
                            if raw and not raw.startswith("#") and ("://" in raw or raw.startswith("mailto:")):
                                url = raw
                        if url:
                            val = cell.value
                            text = str(val).strip() if val is not None else ""
                            if text and text != url:
                                cells.append(f"{col_name}: {text} | URL: {url}")
                            else:
                                cells.append(f"{col_name}: {url}")
                            continue
                        val = cell.value
                        if val is None:
                            continue
                        text = str(val).strip()
                        if not text:
                            continue
                        # Plain text URL in cell (no hyperlink) – make it explicit so model surfaces it
                        if text.startswith(("http://", "https://")) or "://" in text[:50]:
                            cells.append(f"{col_name}: {text} | URL: {text}")
                        else:
                            cells.append(f"{col_name}: {text}")
                    if cells:
                        rows.append(" | ".join(cells))
                if not rows:
                    continue
                header = f"Sheet: {sheet_name} ({fname})"
                full_text = header + "\n" + "\n".join(rows)
                table_id = f"{Path(path).stem}_{sheet_name}_table"
                if sheet_name in SHEETS_TO_CHUNK:
                    text_chunks = _chunk_table_by_rows(full_text, chunk_size=TABLE_CHUNK_SIZE, row_overlap=TABLE_ROW_OVERLAP)
                else:
                    text_chunks = [full_text]
                for i, chunk in enumerate(text_chunks):
                    docs.append(Document(
                        page_content=chunk,
                        metadata={
                            "source": path,
                            "source_type": "sheet",
                            "document": fname,
                            "sheet_name": sheet_name,
                            "table_id": table_id,
                            "chunk_index": i,
                        }
                    ))
                logger.info("XLSX sheet loaded: path=%s sheet=%s chunks=%s", path, sheet_name, len(text_chunks))
            except Exception as e:
                logger.warning("Failed to load XLSX sheet path=%s sheet=%s: %s", path, sheet_name, e)
                continue
        wb.close()
        logger.info("XLSX loaded: path=%s total_docs=%s", path, len(docs))
    except Exception as e:
        logger.exception("Failed to load XLSX path=%s: %s", path, e)
    return docs


def load_faq_documents() -> List[Document]:
    all_docs = []
    logger.info("load_faq_documents: FAQ_DIR=%s", FAQ_DIR)
    if not os.path.isdir(FAQ_DIR):
        logger.warning("load_faq_documents: FAQ_DIR does not exist or is not a directory")
        return all_docs
    files = [f for f in os.listdir(FAQ_DIR) if os.path.isfile(os.path.join(FAQ_DIR, f))]
    logger.info("load_faq_documents: found %s files in FAQ_DIR", len(files))
    for fname in files:
        fpath = os.path.join(FAQ_DIR, fname)
        ext = os.path.splitext(fname)[1].lower()
        if ext == ".docx":
            added = _load_docx(fpath)
            all_docs.extend(added)
            logger.info("load_faq_documents: file=%s ext=docx added=%s", fname, len(added))
        elif ext == ".xlsx":
            added = _load_xlsx(fpath)
            all_docs.extend(added)
            logger.info("load_faq_documents: file=%s ext=xlsx added=%s", fname, len(added))
        else:
            logger.info("load_faq_documents: skipping file=%s ext=%s", fname, ext)
    logger.info("load_faq_documents: total documents=%s", len(all_docs))
    return all_docs


# -----------------------
# EMBEDDING & INDEX
# -----------------------
_embedding_model = None


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        logger.info("get_embedding_model: initializing embedding model=%s", EMBEDDING_MODEL)
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            logger.error("get_embedding_model: OPENAI_API_KEY is not set")
            raise RuntimeError("OPENAI_API_KEY is not set")
        _embedding_model = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=api_key)
        logger.info("get_embedding_model: embedding model initialized")
    return _embedding_model


def build_index_if_needed():
    version_file = os.path.join(INDEX_DIR, "version.txt")
    logger.info("build_index_if_needed: INDEX_DIR=%s INDEX_VERSION=%s", INDEX_DIR, INDEX_VERSION)
    if os.path.exists(INDEX_DIR):
        stored = None
        if os.path.exists(version_file):
            with open(version_file, "r", encoding="utf-8") as f:
                stored = f.read().strip()
            logger.info("build_index_if_needed: stored version=%s", stored)
        if stored == INDEX_VERSION:
            logger.info("build_index_if_needed: index up to date, skipping build")
            return
        logger.info("build_index_if_needed: version mismatch or no version file, rebuilding index")
        shutil.rmtree(INDEX_DIR, ignore_errors=True)
    if not os.path.isdir(FAQ_DIR):
        logger.error("build_index_if_needed: FAQ_data folder not found at %s", FAQ_DIR)
        raise RuntimeError("FAQ_data folder not found")
    documents = load_faq_documents()
    if not documents:
        logger.error("build_index_if_needed: no documents found in FAQ_data")
        raise RuntimeError("No documents found in FAQ_data")
    logger.info("build_index_if_needed: building FAISS index for %s documents", len(documents))
    embedding = get_embedding_model()
    faiss_store = FAISS.from_documents(documents, embedding)
    os.makedirs(INDEX_DIR, exist_ok=True)
    faiss_store.save_local(INDEX_DIR)
    with open(version_file, "w", encoding="utf-8") as f:
        f.write(INDEX_VERSION)
    logger.info("build_index_if_needed: index saved to %s", INDEX_DIR)


def load_rag():
    logger.info("load_rag: loading from INDEX_DIR=%s", INDEX_DIR)
    if not os.path.exists(INDEX_DIR):
        logger.error("load_rag: INDEX_DIR does not exist")
        raise RuntimeError("FAQ index not found; run build_index_if_needed first")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.error("load_rag: OPENAI_API_KEY is not set")
        raise RuntimeError("OPENAI_API_KEY is not set")
    embedding = get_embedding_model()
    store = FAISS.load_local(INDEX_DIR, embeddings=embedding, allow_dangerous_deserialization=True)
    client = OpenAI(api_key=api_key)
    logger.info("load_rag: FAISS store and OpenAI client loaded successfully")
    return {"store": store, "openai_client": client}


# -----------------------
# GREETING DETECTION (LLM-generated response for hi/hello)
# -----------------------
FAQ_GREETING_FALLBACK = (
    "I'm here to help with Numera's internal knowledge and FAQs. If you have questions about "
    "processes, templates, contacts, or anything in our knowledge base, just ask!"
)

_GREETING_SYSTEM = """You are a friendly assistant. The user just said a greeting (e.g. hi, hello, hey). Reply in 1-2 short sentences: greet them back and briefly say what you can help with. Be warm and concise. No lists, no code, no markdown."""

_GREETING_DETECT_PROMPT = """You are a classifier. Does the following user message contain ONLY a greeting or small talk (e.g. hi, hello, hey, good morning, how are you) with no specific question, request, or task? Reply with exactly one word: YES or NO."""


def _is_greeting_llm(client, text: str) -> bool:
    """Use LLM to detect if message is only a greeting. Falls back to rule-based _is_greeting on failure."""
    if not text or not text.strip():
        return False
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            max_tokens=10,
            messages=[
                {"role": "system", "content": _GREETING_DETECT_PROMPT},
                {"role": "user", "content": f"User message: {text.strip()}"},
            ],
        )
        reply = (resp.choices[0].message.content or "").strip().lower()
        return "yes" in reply
    except Exception:
        return _is_greeting(text)


def _get_greeting_response(client, service_context: str, user_message: str) -> str:
    """Ask LLM for a short greeting reply. Falls back to static message on failure."""
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.7,
            max_tokens=150,
            messages=[
                {"role": "system", "content": f"{_GREETING_SYSTEM}\n\nYour role: {service_context}"},
                {"role": "user", "content": f"User said: {user_message}"},
            ],
        )
        text = (resp.choices[0].message.content or "").strip()
        return text if text else FAQ_GREETING_FALLBACK
    except Exception:
        return FAQ_GREETING_FALLBACK


def _normalize_repeated_chars(s: str) -> str:
    """Collapse repeated letters so 'hiiii' -> 'hi', 'helloooo' -> 'helo'."""
    return re.sub(r"(.)\1+", r"\1", s)


def _is_greeting(text: str) -> bool:
    """True if the query looks like a greeting (hi, hello, etc.) with no real question."""
    if not text or not text.strip():
        return False
    t = text.strip().lower()
    # Normalize repeated letters (e.g. "hiiii" -> "hi", "helloooo" -> "helo")
    t_norm = _normalize_repeated_chars(t)
    greetings = (
        "hi", "hello", "hey", "helo", "hola", "good morning", "good afternoon", "good evening",
        "good day", "howdy", "greetings", "hi there", "hello there", "hey there",
        "how are you", "what's up", "whats up", "how do you do",
    )
    if t_norm in greetings:
        return True
    words = set(_normalize_repeated_chars(w.rstrip("?!.,")) for w in t.split())
    if not words:
        return False
    if words.issubset({"hi", "hello", "hey", "helo", "there", "how", "are", "you", "whats", "what", "up", "doing"}):
        return len(words) <= 6
    return False


# -----------------------
# QUERY CLEANING
# -----------------------
def _clean_query(query: Optional[str]) -> str:
    """Strip leading/trailing whitespace and collapse multiple spaces to one."""
    if query is None:
        return ""
    s = str(query).strip()
    if not s:
        return ""
    return " ".join(s.split())


# -----------------------
# ANSWER LOGIC (with memory: chat_history + optional prev-question retrieval)
# -----------------------
def answer_faq_question(
    question: str,
    rag: dict,
    session_id: Optional[str] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    session_id = session_id or str(uuid4())
    prev_turns = list(chat_history or [])
    logger.info(
        "answer_faq_question: session_id=%s question_len=%s prev_turns=%s",
        session_id, len(question or ""), len(prev_turns),
    )
    # Greeting: LLM-based detection, then LLM-generated friendly intro
    client = rag["openai_client"]
    if _is_greeting_llm(client, question or ""):
        greeting_content = _get_greeting_response(
            client,
            "Numera internal knowledge and FAQ assistant. You help with processes, templates, contacts, and knowledge base questions.",
            question or "",
        )
        updated_chat_history = prev_turns + [{"user": question, "assistant": greeting_content}]
        return {
            "success": True,
            "content": greeting_content,
            "session_id": session_id,
            "chat_history": updated_chat_history,
            "input_tokens": 0,
            "output_tokens": 0,
        }

    store = rag["store"]
    client = rag["openai_client"]
    retrieved = list(store.similarity_search(question, k=TOP_K) or [])
    logger.info("answer_faq_question: similarity_search(question) returned %s docs (chunks)", len(retrieved))
    for i, doc in enumerate(retrieved):
        meta = doc.metadata or {}
        logger.info(
            "answer_faq_question: retrieved_chunk[%s] source_type=%s document=%s sheet=%s",
            i + 1, meta.get("source_type"), meta.get("document"), meta.get("sheet_name"),
        )
        logger.info("answer_faq_question: retrieved_chunk[%s] full_content:\n%s", i + 1, (doc.page_content or "").strip())
    if prev_turns:
        last_user_q = (prev_turns[-1].get("user") or prev_turns[-1].get("question") or "").strip()
        logger.info("answer_faq_question: last_user_q=%s same_as_current=%s", bool(last_user_q), last_user_q == question)
        if last_user_q and last_user_q != question:
            retrieved_prev = store.similarity_search(last_user_q, k=TOP_K) or []
            logger.info("answer_faq_question: similarity_search(last_user_q) returned %s docs, merging", len(retrieved_prev))
            seen_keys = set()
            merged = []
            for doc in retrieved_prev + retrieved:
                meta = doc.metadata or {}
                src = meta.get("source") or ""
                doc_name = meta.get("document") or meta.get("source") or ""
                sheet = meta.get("sheet_name") or ""
                key = (src, sheet, (doc.page_content or "")[:120])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                merged.append(doc)
            retrieved = merged[: TOP_K * 2]
            logger.info("answer_faq_question: after merge retrieved=%s chunks", len(retrieved))
            for i, doc in enumerate(retrieved):
                meta = doc.metadata or {}
                logger.info(
                    "answer_faq_question: merged_chunk[%s] source_type=%s document=%s sheet=%s",
                    i + 1, meta.get("source_type"), meta.get("document"), meta.get("sheet_name"),
                )
                logger.info("answer_faq_question: merged_chunk[%s] full_content:\n%s", i + 1, (doc.page_content or "").strip())

    if not retrieved:
        logger.warning("answer_faq_question: no retrieved docs, returning UNAVAILABLE_MESSAGE")
        return {
            "success": False,
            "content": UNAVAILABLE_MESSAGE,
            "session_id": session_id,
            "chat_history": prev_turns,
            "input_tokens": 0,
            "output_tokens": 0,
        }

    seen = set()
    context_parts = []
    for doc in retrieved:
        content = (doc.page_content or "").strip()
        if not content:
            continue
        meta = doc.metadata or {}
        src_type = meta.get("source_type") or "document"
        doc_name = meta.get("document") or os.path.basename(meta.get("source") or "")
        sheet = meta.get("sheet_name") or ""
        key = (doc_name, sheet, content[:100])
        if key in seen:
            continue
        seen.add(key)
        label = f"[{src_type}]"
        if sheet:
            label += f" Sheet: {sheet}"
        label += f" Document: {doc_name}"
        context_parts.append(f"{label}\n{content}")
    context_str = "\n\n---\n\n".join(context_parts)
    logger.info(
        "answer_faq_question: context built parts=%s context_len=%s",
        len(context_parts), len(context_str),
    )
    # Log selected chunks count and full content of each chunk
    logger.info("answer_faq_question: selected_chunks count=%s", len(context_parts))
    for i, part in enumerate(context_parts):
        logger.info("answer_faq_question: selected_chunk[%s] full_content:\n%s", i + 1, part)

    messages = [{"role": "system", "content": FAQ_SYSTEM_PROMPT}]
    for turn in prev_turns:
        u = (turn.get("user") or turn.get("question") or "").strip()
        a = (turn.get("assistant") or turn.get("answer") or "").strip()
        if u:
            messages.append({"role": "user", "content": u})
        if a:
            messages.append({"role": "assistant", "content": a})
    follow_up_note = ""
    if prev_turns:
        follow_up_note = (
            "The question below may be a follow-up. Use the conversation context to interpret it. "
            "Answer only from the indexed excerpts.\n\n"
        )
    current_user_msg = f"""Indexed excerpts (index / sheet / document content):

{context_str}

---
{follow_up_note}Current question: {question}

Search the excerpts for anything related to the question (topic name, reference link, URL, SPOC, due date). If something relevant is present, answer from it; only say the information is not available when nothing relevant appears in the excerpts. Include URLs only when they appear in the excerpts."""
    messages.append({"role": "user", "content": current_user_msg})
    total_chars = sum(len(m.get("content") or "") for m in messages)
    logger.info("answer_faq_question: messages count=%s total_content_chars=%s", len(messages), total_chars)

    try:
        logger.info("answer_faq_question: calling OpenAI chat.completions.create model=gpt-4o-mini")
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            max_tokens=2000,
            messages=messages,
        )
        usage = getattr(resp, "usage", None)
        input_tokens = (
            getattr(usage, "input_tokens", None) or getattr(usage, "prompt_tokens", None) or 0
        )
        output_tokens = (
            getattr(usage, "output_tokens", None) or getattr(usage, "completion_tokens", None) or 0
        )
        answer = (resp.choices[0].message.content or "").strip()
        logger.info("answer_faq_question: LLM raw response len=%s", len(answer or ""))
        logger.info("answer_faq_question: LLM raw response (first 500 chars): %s", (answer or "(empty)")[:500])
        looks_unavail = _looks_like_unavailable(answer)
        if not answer or looks_unavail:
            if looks_unavail:
                logger.info("answer_faq_question: response matched _looks_like_unavailable, replacing with UNAVAILABLE_MESSAGE")
            else:
                logger.info("answer_faq_question: empty response, using UNAVAILABLE_MESSAGE")
            answer = UNAVAILABLE_MESSAGE
        updated_chat_history = prev_turns + [{"user": question, "assistant": answer}]
        logger.info("answer_faq_question: success=True returning content_len=%s", len(answer))
        return {
            "success": True,
            "content": answer,
            "session_id": session_id,
            "chat_history": updated_chat_history,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
    except Exception as e:
        logger.exception("answer_faq_question: FAQ LLM call failed: %s", e)
        logger.info("answer_faq_question: returning success=False due to exception")
        return {
            "success": False,
            "content": UNAVAILABLE_MESSAGE,
            "session_id": session_id,
            "chat_history": prev_turns,
            "input_tokens": 0,
            "output_tokens": 0,
        }


def _looks_like_unavailable(text: str) -> bool:
    t = text.lower()
    result = (
        UNAVAILABLE_MESSAGE.lower() in t
        or "not available in the numera faq" in t
        or "can't find" in t
        or "cannot find" in t
        or "not in the indexed" in t
    )
    if result:
        logger.info("_looks_like_unavailable: True (text snippet): %s", (text or "")[:200])
    return result


# -----------------------
# SESSION STORAGE (memory for follow-ups)
# -----------------------
MAX_TURNS_PER_SESSION = 20
_session_chat_history: Dict[str, List[Dict[str, str]]] = {}


def _get_session_chat_history(session_id: str) -> List[Dict[str, str]]:
    if not session_id:
        logger.info("_get_session_chat_history: empty session_id, returning []")
        return []
    turns = list(_session_chat_history.get(session_id, []))
    logger.info("_get_session_chat_history: session_id=%s turns=%s", session_id, len(turns))
    return turns


def _save_session_chat_history(session_id: str, chat_history: List[Dict[str, str]]) -> None:
    if not session_id:
        logger.info("_save_session_chat_history: empty session_id, skipping")
        return
    trimmed = chat_history[-MAX_TURNS_PER_SESSION:] if len(chat_history) > MAX_TURNS_PER_SESSION else chat_history
    _session_chat_history[session_id] = trimmed
    logger.info("_save_session_chat_history: session_id=%s saved_turns=%s trimmed=%s", session_id, len(trimmed), len(chat_history) > MAX_TURNS_PER_SESSION)


# -----------------------
# FASTAPI
# -----------------------
app = FastAPI(title="Numera FAQ – Internal Knowledge Assistant")


class FAQQuery(BaseModel):
    question: str
    session_id: Optional[str] = None
    chat_history: Optional[List[Dict[str, str]]] = None


class FAQResponse(BaseModel):
    success: bool
    message: str
    content: str
    session_id: Optional[str] = None
    chat_history: Optional[List[Dict[str, str]]] = None


@app.on_event("startup")
def on_startup():
    logger.info("on_startup: starting Numera FAQ initialization")
    build_index_if_needed()
    app.state.rag = load_rag()
    logger.info("on_startup: Numera FAQ initialization complete")


def _get_rag():
    rag = getattr(app.state, "rag", None)
    if not rag:
        logger.error("_get_rag: RAG not initialized on app.state")
        raise HTTPException(500, "RAG not initialized")
    return rag


@app.post("/faq_ask", response_model=FAQResponse)
async def faq_ask(req: FAQQuery):
    session_id = req.session_id or str(uuid4())
    set_session_id(session_id)
    question = _clean_query(req.question)
    log_request(logger, "POST /faq_ask", {
        "question": question[:500],
        "session_id": session_id,
        "chat_history_turns": len(req.chat_history or []),
    }, session_id)

    rag = _get_rag()
    use_req_history = bool(req.chat_history and len(req.chat_history) > 0)
    chat_history = req.chat_history if use_req_history else _get_session_chat_history(session_id)
    logger.info("faq_ask: chat_history source=%s turns=%s", "request" if use_req_history else "session", len(chat_history))
    out = answer_faq_question(question, rag, session_id=session_id, chat_history=chat_history)

    log_response(logger, "POST /faq_ask", {
        "success": out.get("success"),
        "session_id": session_id,
        "content_length": len(out.get("content") or ""),
        "input_tokens": out.get("input_tokens", 0),
        "output_tokens": out.get("output_tokens", 0),
        "total_tokens": (out.get("input_tokens", 0) + out.get("output_tokens", 0)),
    }, session_id)

    if out.get("chat_history"):
        _save_session_chat_history(session_id, out["chat_history"])
    logger.info("faq_ask: returning success=%s content_len=%s", out.get("success"), len(out.get("content") or ""))
    return FAQResponse(
        success=out["success"],
        message="FAQ answered" if out["success"] else "Information not in indexed documents",
        content=out["content"],
        session_id=out.get("session_id"),
        chat_history=out.get("chat_history"),
    )


# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run("numera_faq:app", host="0.0.0.0", port=7202, reload=True)
