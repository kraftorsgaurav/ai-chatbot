"""
Chat Search Service

Searches MongoDB `evachatbot.chats` collection by keyword across
`question` and `answer` fields. Supports:
  - Partial / substring matching (case-insensitive regex)
  - Optional filters: userId, roomId
  - Pagination: page + limit

Endpoint: GET /search/chats?q=<keyword>&userId=<id>&roomId=<id>&page=1&limit=20
"""

import os
import re
from typing import Any, Dict, List, Optional
from datetime import datetime

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from dotenv import load_dotenv
from motor.motor_asyncio import AsyncIOMotorClient
from bson import ObjectId
from logging_config import get_logger

load_dotenv()

logger = get_logger("search")

# ──────────────────────────────────────────────
# MONGODB CONNECTION
# ──────────────────────────────────────────────
MONGODB_URI = os.getenv("MONGODB_URI")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME")
MONGO_CHATS_COLLECTION = os.getenv("MONGO_CHATS_COLLECTION")

if not MONGODB_URI:
    logger.warning("MONGODB_URI is not set – search endpoints will fail at runtime.")

_mongo_client: Optional[AsyncIOMotorClient] = None


def get_mongo_client() -> AsyncIOMotorClient:
    global _mongo_client
    if _mongo_client is None:
        if not MONGODB_URI:
            raise HTTPException(status_code=500, detail="MONGODB_URI is not configured.")
        _mongo_client = AsyncIOMotorClient(MONGODB_URI)
    return _mongo_client


def get_chats_collection():
    return get_mongo_client()[MONGO_DB_NAME][MONGO_CHATS_COLLECTION]


# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────
def _serialize_doc(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Convert ObjectId / datetime to JSON-safe types."""
    result = {}
    for key, val in doc.items():
        if isinstance(val, ObjectId):
            result[key] = str(val)
        elif isinstance(val, datetime):
            result[key] = val.isoformat()
        else:
            result[key] = val
    return result


def _highlight(text: str, keyword: str) -> str:
    """Wrap every occurrence of keyword in <mark>…</mark> for frontend highlight."""
    if not text or not keyword:
        return text
    escaped = re.escape(keyword)
    return re.sub(f"({escaped})", r"<mark>\1</mark>", text, flags=re.IGNORECASE)


def _snippet(text: str, keyword: str, window: int = 120) -> str:
    """
    Return a short snippet (~window chars) around the first match so the
    frontend can show context without loading the full message.
    """
    if not text or not keyword:
        return text[:window]
    idx = text.lower().find(keyword.lower())
    if idx == -1:
        return text[:window]
    start = max(0, idx - window // 2)
    end = min(len(text), idx + window // 2)
    snippet = text[start:end]
    if start > 0:
        snippet = "…" + snippet
    if end < len(text):
        snippet = snippet + "…"
    return snippet


# ──────────────────────────────────────────────
# RESPONSE MODELS
# ──────────────────────────────────────────────
class ChatSearchResult(BaseModel):
    id: str
    roomId: Optional[str] = None
    userId: Optional[str] = None
    question: Optional[str] = None
    answer: Optional[str] = None
    question_snippet: Optional[str] = None
    answer_snippet: Optional[str] = None
    question_highlighted: Optional[str] = None
    answer_highlighted: Optional[str] = None
    matched_in: List[str] = []          # ["question"] / ["answer"] / ["question", "answer"]
    createdAt: Optional[str] = None
    updatedAt: Optional[str] = None


class ChatSearchResponse(BaseModel):
    success: bool
    query: str
    total: int
    page: int
    limit: int
    total_pages: int
    results: List[ChatSearchResult]


# ──────────────────────────────────────────────
# FASTAPI APP
# ──────────────────────────────────────────────
app = FastAPI(title="EVA Chat Search", version="1.0.0")


@app.get("/search/chats", response_model=ChatSearchResponse)
async def search_chats(
    q: str = Query(..., min_length=1, description="Search keyword"),
    userId: Optional[str] = Query(None, description="Filter by userId"),
    roomId: Optional[str] = Query(None, description="Filter by roomId"),
    page: int = Query(1, ge=1, description="Page number (1-based)"),
    limit: int = Query(20, ge=1, le=100, description="Results per page"),
):
    """
    Search chat messages (question + answer) in MongoDB for a keyword.

    - Partial match: returns results where the keyword appears anywhere in the question or answer.
    - Case-insensitive.
    - Filters by userId and/or roomId when provided.
    - Returns snippet and highlighted versions of matching fields.
    """
    logger.info("search_chats: q=%s userId=%s roomId=%s page=%s limit=%s", q, userId, roomId, page, limit)

    collection = get_chats_collection()
    keyword_pattern = re.escape(q.strip())
    regex = {"$regex": keyword_pattern, "$options": "i"}   # case-insensitive

    # Build MongoDB query
    mongo_filter: Dict[str, Any] = {
        "deleted": {"$ne": True},   # exclude soft-deleted chats
        "$or": [
            {"question": regex},
            {"answer": regex},
        ],
    }
    if userId:
        mongo_filter["userId"] = userId
    if roomId:
        mongo_filter["roomId"] = roomId

    skip = (page - 1) * limit

    try:
        total = await collection.count_documents(mongo_filter)
        cursor = (
            collection.find(mongo_filter)
            .sort("createdAt", -1)      # newest first
            .skip(skip)
            .limit(limit)
        )
        docs = await cursor.to_list(length=limit)
    except Exception as e:
        logger.exception("search_chats: MongoDB query failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

    results: List[ChatSearchResult] = []
    kw = q.strip()

    for doc in docs:
        d = _serialize_doc(doc)
        question_text = d.get("question") or ""
        answer_text = d.get("answer") or ""

        matched_in = []
        if re.search(keyword_pattern, question_text, re.IGNORECASE):
            matched_in.append("question")
        if re.search(keyword_pattern, answer_text, re.IGNORECASE):
            matched_in.append("answer")

        results.append(ChatSearchResult(
            id=d.get("_id", ""),
            roomId=d.get("roomId"),
            userId=d.get("userId"),
            question=question_text,
            answer=answer_text,
            question_snippet=_snippet(question_text, kw) if "question" in matched_in else None,
            answer_snippet=_snippet(answer_text, kw) if "answer" in matched_in else None,
            question_highlighted=_highlight(question_text, kw) if "question" in matched_in else None,
            answer_highlighted=_highlight(answer_text, kw) if "answer" in matched_in else None,
            matched_in=matched_in,
            createdAt=d.get("createdAt"),
            updatedAt=d.get("updatedAt"),
        ))

    total_pages = max(1, (total + limit - 1) // limit)

    logger.info("search_chats: total=%s returned=%s page=%s/%s", total, len(results), page, total_pages)
    return ChatSearchResponse(
        success=True,
        query=q,
        total=total,
        page=page,
        limit=limit,
        total_pages=total_pages,
        results=results,
    )


@app.get("/search/chats/rooms")
async def search_chats_grouped_by_room(
    q: str = Query(..., min_length=1, description="Search keyword"),
    userId: Optional[str] = Query(None, description="Filter by userId"),
    limit: int = Query(10, ge=1, le=50, description="Max number of rooms to return"),
):
    """
    Search chats and group results by roomId.
    Returns a list of rooms that contain at least one matching message,
    with the first matching message per room as a preview.
    Useful for showing matched rooms in a sidebar.
    """
    logger.info("search_chats_grouped_by_room: q=%s userId=%s limit=%s", q, userId, limit)

    collection = get_chats_collection()
    keyword_pattern = re.escape(q.strip())
    regex = {"$regex": keyword_pattern, "$options": "i"}

    mongo_filter: Dict[str, Any] = {
        "deleted": {"$ne": True},
        "$or": [
            {"question": regex},
            {"answer": regex},
        ],
    }
    if userId:
        mongo_filter["userId"] = userId

    pipeline = [
        {"$match": mongo_filter},
        {"$sort": {"createdAt": -1}},
        {
            "$group": {
                "_id": "$roomId",
                "roomId": {"$first": "$roomId"},
                "userId": {"$first": "$userId"},
                "preview_question": {"$first": "$question"},
                "preview_answer": {"$first": "$answer"},
                "match_count": {"$sum": 1},
                "latest_match": {"$first": "$createdAt"},
            }
        },
        {"$sort": {"latest_match": -1}},
        {"$limit": limit},
    ]

    try:
        cursor = collection.aggregate(pipeline)
        groups = await cursor.to_list(length=limit)
    except Exception as e:
        logger.exception("search_chats_grouped_by_room: MongoDB aggregation failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

    kw = q.strip()
    rooms = []
    for g in groups:
        q_text = g.get("preview_question") or ""
        a_text = g.get("preview_answer") or ""
        match_in_q = bool(re.search(keyword_pattern, q_text, re.IGNORECASE))
        match_in_a = bool(re.search(keyword_pattern, a_text, re.IGNORECASE))
        rooms.append({
            "roomId": g.get("roomId") or str(g.get("_id", "")),
            "userId": g.get("userId"),
            "match_count": g.get("match_count", 0),
            "latest_match": g.get("latest_match").isoformat() if isinstance(g.get("latest_match"), datetime) else str(g.get("latest_match", "")),
            "preview": _snippet(q_text if match_in_q else a_text, kw),
            "matched_in": (["question"] if match_in_q else []) + (["answer"] if match_in_a else []),
        })

    return {
        "success": True,
        "query": q,
        "total_rooms": len(rooms),
        "rooms": rooms,
    }


@app.get("/search/health")
async def search_health():
    """Check MongoDB connectivity."""
    try:
        client = get_mongo_client()
        await client.admin.command("ping")
        return {"status": "ok", "mongodb": "connected", "database": MONGO_DB_NAME}
    except Exception as e:
        return {"status": "error", "mongodb": str(e)}
