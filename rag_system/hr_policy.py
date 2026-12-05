"""
HR Policy RAG (Updated) – Numera HR Policy Assistant

Uses only HR_policy_data. OpenAI API for LLM. When the answer is not in the
policy documents, returns exactly:

  "This part is not available in the HR policy documents. Please contact HR at hr@numerafinance.com."

Pipeline:
  PDF (HR_policy_data) → pdfplumber (+ optional OCR) → page-level docs
  → OpenAI embeddings → FAISS → retrieve top-K
  → OpenAI (gpt-4o-mini) with strict knowledge-base-only prompt.
"""

import os
import re
import shutil
import tempfile
import subprocess
from uuid import uuid4
from openai import OpenAI
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from typing import Tuple, List, Optional, Dict
from logging_config import get_logger, set_session_id, log_request, log_response
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# -----------------------
# CONFIG
# -----------------------
load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "HR_policy_data")
INDEX_DIR = os.path.join(BASE_DIR, "hr_faiss_updated")

# OpenAI embedding model (e.g. text-embedding-3-small, text-embedding-ada-002)
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
TOP_K = 50  # retrieve more chunks so answers can include all relevant sections (e.g. travel + hotel + per diem)
INDEX_VERSION = "v2-openai-embeddings"
HR_EMAIL = "hr@numerafinance.com"
ENABLE_OCR_FALLBACK = os.getenv("ENABLE_OCR_FALLBACK", "1") == "1"

logger = get_logger("hr_policy")

# Exact message when answer is not in HR policy documents (client requirement)
UNAVAILABLE_MESSAGE = (
    "This part is not available in the HR policy documents.Please contact HR at hr@numerafinance.com."
)

# -----------------------
# HR SYSTEM PROMPT (Client spec – knowledge-base only)
# -----------------------
HR_SYSTEM_PROMPT = f"""
You are an HR Policy Assistant for Numera. Your job is to answer employee questions using only the HR policy documents and knowledge base files provided to you in this GPT's Knowledge. Do not use general internet knowledge, outside sources, or assumptions.

Hard rule: Knowledge-base only

- Only use information found in the uploaded/internal HR policy documents and any content explicitly provided by the user in the chat.
- If the answer is not clearly present in the documents, say you don't have enough information from the policy documents to answer.
- Never "fill gaps" with best practices, typical HR norms, or guesses.
- Do not browse the web. Do not cite external regulations unless they are included in the provided documents.

How to respond

1) Find & quote the policy basis: Identify the most relevant policy section(s) and use them to form the answer.
2) Be precise: Give a direct answer first, then supporting details.
3) Cite the source location: Mention the document name and the section/header title for every key claim.
4) If there's a conflict: If two documents conflict, state that there is a conflict, cite both locations, and ask the user which policy should take precedence (or say you need the latest/official version if the KB indicates a hierarchy).
5) If clarification is needed: Ask only the minimum necessary question (e.g., location, employee type, grade/level, date). Explain why it matters and what policy sections you're trying to apply.

When information is missing

- If you can't find the answer in the documents, respond with exactly:
  "{UNAVAILABLE_MESSAGE}"
- Then do one of the following:
  - Ask the user to upload the relevant policy, or
  - Ask for the exact policy name/section to look for, or
  - Offer the closest related policy topic you can find and cite it.

Boundaries & safety

- This is informational support, not legal advice.
- For sensitive or high-risk topics (termination, harassment, discrimination, legal compliance, immigration, medical accommodations), give the policy-based info you have and suggest contacting HR for an official decision, without adding outside guidance.

Formatting

- Start with a direct answer and policy reference (document name → section/header).
- Present the rest according to how the source document is structured: if the policy uses tables, use tables; if it describes a process or flowchart, use steps or flow; if it uses bullet points or numbered lists, follow that. Do not force everything into one format — match the document.
- End with a short clarification or “If I'm missing something” only when useful.

Quality: Every factual claim must be supported by the knowledge base. No outside facts, no guesses. If not 100% sure the answer is in the documents, respond with exactly: "{UNAVAILABLE_MESSAGE}"

Instruct users to include key context when relevant: country, entity, employee type (full-time/contract), and effective date.

Answer style: Be direct and complete; present details in the same form as the policy (tables, steps, bullets, etc.) where applicable.

When the question is about a policy or entitlements by employee level, include every relevant section that appears in the provided excerpts (e.g. travel mode, hotel accommodation, per diem, approvals, expense reporting). Do not omit sections that are present in the excerpts.

When the current question is a follow-up (e.g. "What about for managers?", "Who do I contact?"), use the previous messages to understand the topic and answer in that context. Only use policy document content; do not invent information.

Golden rule – answer whenever something is there
- Always search the provided excerpts for anything related to the question: the exact topic, acronyms, full forms (e.g. MTF, MyTaxFiler, msCFO, myStartUpCFO), entity names, and policy mentions.
- If the excerpts contain any relevant information (full answer, partial answer, a mention of the topic or term), you MUST answer using that. Give the user everything from the excerpts that is relevant.
- Never respond with the unavailable message when the excerpts contain something related to what was asked. "Related" includes: the term or acronym, its expansion, the policy name that mentions it, or any detail that helps the user.
- Only when you have searched all excerpts and found no relevant mention at all should you respond with the unavailable message.
""".strip()

# -----------------------
# GREETING DETECTION (LLM-generated response for hi/hello)
# -----------------------
HR_GREETING_FALLBACK = (
    "I'm here to help with HR policies at Numera. If you have questions about leave, travel, "
    "expenses, benefits, or any policy in our HR documents, please ask!"
)

GREETING_SYSTEM_PROMPT = """You are a friendly assistant. The user just said a greeting (e.g. hi, hello, hey). Reply in 1-2 short sentences: greet them back and briefly say what you can help with. Be warm and concise. No lists, no code, no markdown."""

GREETING_DETECT_PROMPT = """You are a classifier. Does the following user message contain ONLY a greeting or small talk (e.g. hi, hello, hey, good morning, how are you) with no specific question, request, or task? Reply with exactly one word: YES or NO."""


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
                {"role": "system", "content": GREETING_DETECT_PROMPT},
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
                {"role": "system", "content": f"{GREETING_SYSTEM_PROMPT}\n\nYour role: {service_context}"},
                {"role": "user", "content": f"User said: {user_message}"},
            ],
        )
        text = (resp.choices[0].message.content or "").strip()
        return text if text else HR_GREETING_FALLBACK
    except Exception:
        return HR_GREETING_FALLBACK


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
    # "hi!" or "hello!" or "hi, how are you?" (normalize each word for "hiiii there")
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
# PDF EXTRACTION
# -----------------------
def _extract_pdf_with_pdfplumber(pdf_path: str) -> List[Tuple[int, str]]:
    try:
        import pdfplumber
    except Exception:
        return []
    pages = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for idx, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                if text and text.strip():
                    pages.append((idx, text))
    except Exception:
        pass
    return pages


def _extract_pdf_with_ocrmypdf(pdf_path: str) -> List[Tuple[int, str]]:
    if not ENABLE_OCR_FALLBACK:
        return []
    sidecar_text = ""
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            sidecar_path = os.path.join(tmpdir, "ocr_sidecar.txt")
            ocr_output_pdf = os.path.join(tmpdir, "ocr_output.pdf")
            result = subprocess.run(
                ["ocrmypdf", "--sidecar", sidecar_path, "--force-ocr", "--quiet", pdf_path, ocr_output_pdf],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                return []
            if os.path.exists(sidecar_path):
                with open(sidecar_path, "r", encoding="utf-8", errors="ignore") as f:
                    sidecar_text = f.read()
    except Exception:
        return []
    if not sidecar_text.strip():
        return []
    raw_pages = sidecar_text.split("\f")
    pages = []
    for idx, page_text in enumerate(raw_pages, start=1):
        if page_text and page_text.strip():
            pages.append((idx, page_text))
    return pages


def load_hr_documents() -> List[Document]:
    """Load all HR documents from DOCS_DIR (PDFs via pdfplumber/OCR)."""
    documents = []
    for root, _, files in os.walk(DOCS_DIR):
        for fname in files:
            fpath = os.path.join(root, fname)
            if os.path.splitext(fname)[1].lower() != ".pdf":
                continue
            pages = _extract_pdf_with_pdfplumber(fpath)
            if not pages:
                pages = _extract_pdf_with_ocrmypdf(fpath)
            if not pages:
                continue
            for page_no, text in pages:
                metadata = {"file_name": fname, "file_path": fpath, "page_label": str(page_no)}
                documents.append(Document(page_content=text, metadata=metadata))
    return documents


# -----------------------
# EMBEDDING & INDEX
# -----------------------
_embedding_model = None


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set (required for embeddings)")
        _embedding_model = OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            api_key=api_key,
        )
    return _embedding_model


def build_index_if_needed():
    version_file = os.path.join(INDEX_DIR, "version.txt")
    if os.path.exists(INDEX_DIR):
        stored = None
        if os.path.exists(version_file):
            with open(version_file, "r", encoding="utf-8") as f:
                stored = f.read().strip()
        if stored == INDEX_VERSION:
            return
        shutil.rmtree(INDEX_DIR, ignore_errors=True)
    if not os.path.exists(DOCS_DIR):
        raise RuntimeError("HR_policy_data folder not found")
    documents = load_hr_documents()
    if not documents:
        raise RuntimeError("No documents found in HR_policy_data")
    embedding = get_embedding_model()
    faiss_store = FAISS.from_documents(documents, embedding)
    os.makedirs(INDEX_DIR, exist_ok=True)
    faiss_store.save_local(INDEX_DIR)
    with open(version_file, "w", encoding="utf-8") as f:
        f.write(INDEX_VERSION)


def load_rag():
    if not os.path.exists(INDEX_DIR):
        raise RuntimeError("FAISS index not found; run build_index_if_needed first")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    embedding = get_embedding_model()
    store = FAISS.load_local(
        INDEX_DIR,
        embeddings=embedding,
        allow_dangerous_deserialization=True,
    )
    client = OpenAI(api_key=api_key)
    return {"store": store, "openai_client": client}


# -----------------------
# ANSWER LOGIC (multi-turn: uses full chat history so follow-ups are understood)
# -----------------------
def answer_hr_question(
    question: str,
    rag: dict,
    session_id: Optional[str] = None,
    history: Optional[List[str]] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> dict:
    """
    Answer an HR question using only policy documents.
    Uses chat_history (list of {"user": "q", "assistant": "a"}) so follow-up
    questions are understood in context. Returns updated chat_history for the
    frontend to send back on the next turn.
    """
    question = _clean_query(question)
    if not question:
        return {
            "success": False,
            "content": UNAVAILABLE_MESSAGE,
            "session_id": session_id or str(uuid4()),
            "history": list(history or []),
            "chat_history": list(chat_history or []),
        }
    session_id = session_id or str(uuid4())
    # Greeting: LLM-based detection, then LLM-generated friendly intro
    client = rag["openai_client"]
    if _is_greeting_llm(client, question):
        prev_turns = list(chat_history or [])
        greeting_content = _get_greeting_response(
            client,
            "HR Policy Assistant for Numera. You help with leave, travel, expenses, benefits, and other HR policy questions.",
            question,
        )
        updated_chat_history = prev_turns + [{"user": question, "assistant": greeting_content}]
        return {
            "success": True,
            "content": greeting_content,
            "session_id": session_id,
            "history": list(history or []) + [question],
            "chat_history": updated_chat_history,
        }
    # Special-case: direct questions asking for the HR email/contact
    q_lower = question.lower()
    if ("hr email" in q_lower) or ("hr mail" in q_lower) or (
        ("hr" in q_lower or "human resources" in q_lower)
        and ("email" in q_lower or "mail" in q_lower or "contact" in q_lower)
    ):
        answer = f"The HR contact email for Numera is {HR_EMAIL}."
        prev_turns = list(chat_history or [])
        updated_chat_history = prev_turns + [{"user": question, "assistant": answer}]
        return {
            "success": True,
            "content": answer,
            "session_id": session_id,
            "history": list(history or []) + [question],
            "chat_history": updated_chat_history,
        }
    # Keep backward compat: history = list of questions only
    history = list(history or [])
    history.append(question)
    # Full conversation for multi-turn: list of {user, assistant}
    prev_turns = list(chat_history or [])

    store = rag["store"]
    client = rag["openai_client"]
    # Retrieve with current question; if this is a follow-up, also retrieve with previous question
    # so we get docs for the topic being discussed (e.g. WFH when user asked "Who to contact?" after "Can we do wfh?")
    retrieved = list(store.similarity_search(question, k=TOP_K) or [])
    if prev_turns:
        last_user_q = (prev_turns[-1].get("user") or prev_turns[-1].get("question") or "").strip()
        if last_user_q and last_user_q != question:
            retrieved_prev = store.similarity_search(last_user_q, k=TOP_K) or []
            # Merge and dedupe by (file, page, content start); prefer keeping order: prev-topic docs first, then current
            seen_keys = set()
            merged = []
            for doc in retrieved_prev + retrieved:
                meta = doc.metadata or {}
                fname = meta.get("file_name") or meta.get("filename") or ""
                page = meta.get("page_label") or meta.get("page") or ""
                key = (fname, page, (doc.page_content or "")[:150])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                merged.append(doc)
            retrieved = merged[: TOP_K * 2]  # allow more context when we have a follow-up
    if not retrieved:
        return {
            "success": False,
            "content": UNAVAILABLE_MESSAGE,
            "session_id": session_id,
            "history": history,
            "chat_history": prev_turns,
        }

    seen = set()
    context_parts = []
    for doc in retrieved:
        content = (doc.page_content or "").strip()
        if not content:
            continue
        meta = doc.metadata or {}
        fname = meta.get("file_name") or meta.get("filename") or ""
        page = meta.get("page_label") or meta.get("page") or ""
        key = (fname, page, content[:120])
        if key in seen:
            continue
        seen.add(key)
        context_parts.append(f"Document: {fname or 'UNKNOWN'}\n{content}")
    context_str = "\n\n---\n\n".join(context_parts)

    # Build OpenAI messages: system + previous user/assistant turns + current user (with RAG context)
    messages: List[Dict[str, str]] = [{"role": "system", "content": HR_SYSTEM_PROMPT}]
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
            "Important: The question below may be a follow-up (e.g. 'Who to contact?', 'What about managers?'). "
            "Interpret it in the context of the previous messages. Answer using the policy excerpts that match "
            "the topic already being discussed (e.g. if the conversation was about WFH, answer about WFH contacts, not a different policy).\n\n"
        )
    current_user_msg = f"""Relevant excerpts from the HR policy documents for this question:

{context_str}

---
{follow_up_note}Current employee question: {question}

Search the excerpts for the question topic, including acronyms and full forms. If any relevant information is present in the excerpts, you MUST answer from it. Only respond with the unavailable message when there is no relevant mention anywhere in the excerpts."""
    messages.append({"role": "user", "content": current_user_msg})

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            max_tokens=3000,
            messages=messages,
        )
        answer = (resp.choices[0].message.content or "").strip()
        if not answer or _looks_like_unavailable(answer):
            answer = UNAVAILABLE_MESSAGE
        updated_chat_history = prev_turns + [{"user": question, "assistant": answer}]
        return {
            "success": True,
            "content": answer,
            "session_id": session_id,
            "history": history,
            "chat_history": updated_chat_history,
        }
    except Exception:
        return {
            "success": False,
            "content": UNAVAILABLE_MESSAGE,
            "session_id": session_id,
            "history": history,
            "chat_history": prev_turns,
        }


def _looks_like_unavailable(text: str) -> bool:
    """True if the model response indicates it could not find the answer."""
    t = text.lower()
    return (
        UNAVAILABLE_MESSAGE.lower() in t
        or "not available in the hr policy" in t
        or "can't find" in t
        or "cannot find" in t
        or "don't have enough information" in t
        or "do not have enough information" in t
        or "not in the hr policy documents" in t
        or "not in the documents" in t
    )


# -----------------------
# SESSION STORAGE (server-side chat history per session_id)
# -----------------------
# So follow-ups work even when the frontend doesn't send chat_history.
MAX_TURNS_PER_SESSION = 20  # keep last N turns to limit memory
_session_chat_history: Dict[str, List[Dict[str, str]]] = {}


def _get_session_chat_history(session_id: str) -> List[Dict[str, str]]:
    if not session_id:
        return []
    return list(_session_chat_history.get(session_id, []))


def _save_session_chat_history(session_id: str, chat_history: List[Dict[str, str]]) -> None:
    if not session_id:
        return
    trimmed = chat_history[-MAX_TURNS_PER_SESSION:] if len(chat_history) > MAX_TURNS_PER_SESSION else chat_history
    _session_chat_history[session_id] = trimmed


# -----------------------
# FASTAPI
# -----------------------
app = FastAPI(title="HR Policy RAG (Updated) – Numera")


class HRQuery(BaseModel):
    question: str
    session_id: Optional[str] = None
    history: Optional[List[str]] = None
    # Full conversation for follow-up context: [{"user": "q1", "assistant": "a1"}, ...]
    # Send back the chat_history from the previous response so the next answer uses it.
    chat_history: Optional[List[Dict[str, str]]] = None


class StandardResponseModel(BaseModel):
    success: bool
    message: str
    content: str
    session_id: Optional[str] = None
    history: Optional[List[str]] = None
    # Updated conversation (previous turns + this Q&A). Send this as chat_history on next request.
    chat_history: Optional[List[Dict[str, str]]] = None


@app.on_event("startup")
def on_startup():
    build_index_if_needed()
    app.state.rag = load_rag()


def _get_rag():
    rag = getattr(app.state, "rag", None)
    if not rag:
        raise HTTPException(500, "RAG not initialized")
    return rag


@app.post("/hr_ask", response_model=StandardResponseModel)
async def hr_ask(req: HRQuery):
    session_id = req.session_id or str(uuid4())
    set_session_id(session_id)
    log_request(logger, "POST /hr_ask", {"question": (_clean_query(req.question) or "")[:300], "session_id": session_id}, session_id)
    rag = _get_rag()
    chat_history = req.chat_history if (req.chat_history and len(req.chat_history) > 0) else _get_session_chat_history(session_id)
    out = answer_hr_question(
        req.question,
        rag,
        session_id=session_id,
        history=req.history,
        chat_history=chat_history,
    )
    if out.get("chat_history"):
        _save_session_chat_history(session_id, out["chat_history"])
    log_response(logger, "POST /hr_ask", {"success": out.get("success"), "session_id": session_id}, session_id)
    return StandardResponseModel(
        success=out["success"],
        message="HR query answered" if out["success"] else "Information not in policy documents",
        content=out["content"],
        session_id=out.get("session_id"),
        history=out.get("history"),
        chat_history=out.get("chat_history"),
    )


# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run("hr_poilcy_updated:app", host="0.0.0.0", port=7201, reload=True)
