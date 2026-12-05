"""
Admin Panel – Dashboard APIs

Endpoints:
  GET /admin/dashboard/stats                      – combined total_users, active_users, total_queries
  GET /admin/dashboard/total-users                – total registered users
  GET /admin/dashboard/active-users               – currently online users (status == "online")
  GET /admin/dashboard/total-queries              – total chat queries (optional date range)
  GET /admin/dashboard/prompt-activity-by-hour    – query counts grouped by hour of day
  GET /admin/dashboard/active-users-by-date       – active users grouped by date (with user list)
  GET /admin/dashboard/new-users/day-over-day     – new users today vs yesterday
  GET /admin/dashboard/new-users/week-over-week   – new users this week vs last week
  GET /admin/dashboard/new-users/month-over-month – new users this month vs last month
  GET /admin/dashboard/user-activity-over-time    – cohort retention analysis by join month
  GET /admin/dashboard/users-list                 – paginated, searchable users list with query counts
  GET /admin/dashboard/export-csv                 – download all dashboard user data as CSV
"""

import asyncio
import csv
import io
import os
from typing import Any, Dict, List, Optional
from datetime import datetime, timedelta, timezone

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from motor.motor_asyncio import AsyncIOMotorClient
from logging_config import get_logger
from bson import ObjectId

load_dotenv()

logger = get_logger("admin_panel")

# ──────────────────────────────────────────────
# MONGODB CONNECTION
# ──────────────────────────────────────────────
MONGODB_URI = os.getenv("MONGODB_URI")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "evachatbot")
MONGO_CHATS_COLLECTION = os.getenv("MONGO_CHATS_COLLECTION", "chats")
MONGO_USERS_COLLECTION = "users"

if not MONGODB_URI:
    logger.warning("MONGODB_URI is not set – admin dashboard endpoints will fail at runtime.")

_mongo_client: Optional[AsyncIOMotorClient] = None


def get_mongo_client() -> AsyncIOMotorClient:
    global _mongo_client
    if _mongo_client is None:
        if not MONGODB_URI:
            raise HTTPException(status_code=500, detail="MONGODB_URI is not configured.")
        _mongo_client = AsyncIOMotorClient(MONGODB_URI)
    return _mongo_client


def get_users_collection():
    return get_mongo_client()[MONGO_DB_NAME][MONGO_USERS_COLLECTION]


def get_chats_collection():
    return get_mongo_client()[MONGO_DB_NAME][MONGO_CHATS_COLLECTION]


def get_rooms_collection():
    return get_mongo_client()[MONGO_DB_NAME]["rooms"]


# ──────────────────────────────────────────────
# RESPONSE MODELS
# ──────────────────────────────────────────────
class DashboardStatsResponse(BaseModel):
    success: bool
    total_users: int
    current_active_users: int
    total_queries: int
    from_date: Optional[str] = None
    to_date: Optional[str] = None


class TotalUsersResponse(BaseModel):
    success: bool
    total_users: int


class ActiveUsersResponse(BaseModel):
    success: bool
    current_active_users: int


class TotalQueriesResponse(BaseModel):
    success: bool
    total_queries: int
    from_date: Optional[str] = None
    to_date: Optional[str] = None


# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────
def _parse_date(date_str: Optional[str], end_of_day: bool = False) -> Optional[datetime]:
    """Parse ISO date string (YYYY-MM-DD or full ISO) to UTC datetime."""
    if not date_str:
        return None
    try:
        dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        if end_of_day and len(date_str) <= 10:
            dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999)
        return dt
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid date format '{date_str}'. Use YYYY-MM-DD or ISO 8601."
        )


def _build_date_filter(
    from_date: Optional[str],
    to_date: Optional[str],
    field: str = "createdAt",
) -> dict:
    """Build a MongoDB date range filter for a single date field."""
    date_filter: dict = {}
    parsed_from = _parse_date(from_date, end_of_day=False)
    parsed_to = _parse_date(to_date, end_of_day=True)
    if parsed_from or parsed_to:
        date_filter[field] = {}
        if parsed_from:
            date_filter[field]["$gte"] = parsed_from
        if parsed_to:
            date_filter[field]["$lte"] = parsed_to
    return date_filter


def _build_users_date_filter(
    from_date: Optional[str],
    to_date: Optional[str],
    online_only: bool = False,
) -> dict:
    """
    Build a MongoDB filter for users registered OR modified in the given period.
    When online_only=True, also restricts to status == 'online' so that
    current_active_users is always a subset of total_users for the same period.
    Returns {} (or {"status":"online"}) when no date range is provided.
    """
    parsed_from = _parse_date(from_date, end_of_day=False)
    parsed_to = _parse_date(to_date, end_of_day=True)

    base: dict = {"status": "online"} if online_only else {}

    if not parsed_from and not parsed_to:
        return base

    range_cond: dict = {}
    if parsed_from:
        range_cond["$gte"] = parsed_from
    if parsed_to:
        range_cond["$lte"] = parsed_to

    date_clause = {"$or": [{"createdAt": range_cond}, {"updatedAt": range_cond}]}

    if online_only:
        return {"$and": [{"status": "online"}, date_clause]}
    return date_clause


# ──────────────────────────────────────────────
# FASTAPI APP
# ──────────────────────────────────────────────
app = FastAPI(title="EVA Admin Panel", version="1.0.0")


@app.get("/admin/dashboard/stats", response_model=DashboardStatsResponse)
async def get_dashboard_stats(
    from_date: Optional[str] = Query(None, description="Start date (YYYY-MM-DD or ISO 8601)"),
    to_date: Optional[str] = Query(None, description="End date (YYYY-MM-DD or ISO 8601)"),
):
    """
    Combined dashboard stats:
    - total_users: users registered (createdAt) within the date range, or all time if no range given
    - current_active_users: users active (lastActive) within the date range, or all time if no range given
    - total_queries: chat messages (createdAt) within the date range, or all time if no range given
    """
    logger.info("get_dashboard_stats: from_date=%s to_date=%s", from_date, to_date)

    users_col = get_users_collection()
    chats_col = get_chats_collection()

    # total_users → users registered (createdAt) OR modified (updatedAt) in the period
    users_filter = _build_users_date_filter(from_date, to_date)

    # total_queries → chat messages created in the period (non-deleted)
    # chats_filter = _build_date_filter(from_date, to_date, field="createdAt")
    # chats_filter["deleted"] = {"$ne": True}
    chats_filter = {
        **_build_date_filter(from_date, to_date, field="createdAt"),
        "question": {"$exists": True, "$ne": ""},
        "deleted": {"$ne": True}
    }
    # ACTIVE USERS LOGIC (must match @admin_panel/users.py):
    #   - Base user scope = users_filter (same as /admin/users)
    #   - Active = users in that scope who sent ≥1 prompt in the period
    #     (i.e. have at least one chat in chats_filter)
    try:
        # 1) Find active user IDs from chats within the date range
        active_user_ids = await chats_col.distinct("userId", chats_filter)

        active_oids: list = []
        for uid in active_user_ids or []:
            try:
                active_oids.append(ObjectId(uid))
            except Exception:
                # Skip invalid IDs rather than failing the whole stats call
                continue

        # 2) Build active users filter in the same scope as total_users
        if active_oids:
            and_parts: list = []
            if users_filter:
                and_parts.append(users_filter)
            and_parts.append({"_id": {"$in": active_oids}})
            active_filter: dict = {"$and": and_parts} if len(and_parts) > 1 else and_parts[0]
        else:
            # No active users within the period
            active_filter = {"_id": {"$in": []}}

        # 3) Count total users, active users, and total queries concurrently
        total_users, active_users, total_queries = await asyncio.gather(
            users_col.count_documents(users_filter),
            users_col.count_documents(active_filter),
            chats_col.count_documents(chats_filter),
        )
    except Exception as e:
        logger.exception("get_dashboard_stats: DB query failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Dashboard stats query failed: {str(e)}")

    logger.info(
        "get_dashboard_stats: total_users=%s active_users=%s total_queries=%s",
        total_users, active_users, total_queries,
    )
    return DashboardStatsResponse(
        success=True,
        total_users=total_users,
        current_active_users=active_users,
        total_queries=total_queries,
        from_date=from_date,
        to_date=to_date,
    )



# ──────────────────────────────────────────────
# INTERNAL HELPERS
# ──────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
# 1. PROMPT ACTIVITY BY TIME OF DAY
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/admin/dashboard/prompt-activity-by-hour")
async def get_prompt_activity_by_hour(
    from_date: Optional[str] = Query(None, description="Start date (YYYY-MM-DD or ISO 8601)"),
    to_date: Optional[str] = Query(None, description="End date (YYYY-MM-DD or ISO 8601)"),
):
    """
    Returns query counts grouped by hour of day (0–23).
    Each bucket shows total_queries and successful_queries (answer is non-empty).
    Optional date range on createdAt.
    """
    logger.info("get_prompt_activity_by_hour: from_date=%s to_date=%s", from_date, to_date)
    chats_col = get_chats_collection()
    match_filter = {
    **_build_date_filter(from_date, to_date, field="createdAt"),
    "question": {"$exists": True, "$ne": ""},
    "deleted": {"$ne": True}
}
    pipeline = [
        {"$match": match_filter},
        {
            "$group": {
                "_id": {"$hour": "$createdAt"},
                "total_queries": {"$sum": 1},
                "successful_queries": {
                    "$sum": {
                        "$cond": [
                            {
                                "$and": [
                                    {"$ifNull": ["$answer", False]},
                                    {"$gt": [{"$strLenCP": {"$ifNull": ["$answer", ""]}}, 0]},
                                ]
                            },
                            1,
                            0,
                        ]
                    }
                },
            }
        },
        {"$sort": {"_id": 1}},
    ]

    try:
        cursor = chats_col.aggregate(pipeline)
        results = await cursor.to_list(length=24)
    except Exception as e:
        logger.exception("get_prompt_activity_by_hour: aggregation failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Prompt activity query failed: {str(e)}")

    hour_map = {r["_id"]: r for r in results}
    data = [
        {
            "hour": h,
            "hour_label": f"{h:02d}:00",
            "total_queries": hour_map.get(h, {}).get("total_queries", 0),
            "successful_queries": hour_map.get(h, {}).get("successful_queries", 0),
        }
        for h in range(24)
    ]
    total = sum(d["total_queries"] for d in data)
    logger.info("get_prompt_activity_by_hour: total=%s", total)
    return {"success": True, "total_queries": total, "data": data, "from_date": from_date, "to_date": to_date}


# ══════════════════════════════════════════════════════════════════════════════
# 2. ACTIVE USERS BY DATE
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/admin/dashboard/active-users-by-date")
async def get_active_users_by_date(
    from_date: Optional[str] = Query(None, description="Start date (YYYY-MM-DD or ISO 8601)"),
    to_date: Optional[str] = Query(None, description="End date (YYYY-MM-DD or ISO 8601)"),
):
    """
    Returns users grouped by their updatedAt date.
    Each entry contains the date, active user count, and the list of users (name + email).
    Sorted newest date first.
    """
    logger.info("get_active_users_by_date: from_date=%s to_date=%s", from_date, to_date)
    users_col = get_users_collection()
    match_filter: Dict[str, Any] = _build_date_filter(from_date, to_date, field="updatedAt")

    pipeline = [
        {"$match": match_filter},
        {
            "$group": {
                "_id": {
                    "$dateToString": {"format": "%Y-%m-%d", "date": "$updatedAt"}
                },
                "active_user_count": {"$sum": 1},
                "users": {
                    "$push": {
                        "name": "$name",
                        "email": "$email",
                    }
                },
            }
        },
        {"$sort": {"_id": -1}},
    ]

    try:
        cursor = users_col.aggregate(pipeline)
        results = await cursor.to_list(length=None)
    except Exception as e:
        logger.exception("get_active_users_by_date: aggregation failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Active users by date query failed: {str(e)}")

    data = [
        {"date": r["_id"], "active_user_count": r["active_user_count"], "users": r["users"]}
        for r in results
        if r["_id"]  # skip null lastActive
    ]
    logger.info("get_active_users_by_date: %s date buckets", len(data))
    return {"success": True, "total_dates": len(data), "data": data}


# ══════════════════════════════════════════════════════════════════════════════
# 3. DAY OVER DAY  /  WEEK OVER WEEK  /  MONTH OVER MONTH
# ══════════════════════════════════════════════════════════════════════════════
def _period_filter(start: datetime, end: datetime) -> dict:
    return {"createdAt": {"$gte": start, "$lt": end}}


@app.get("/admin/dashboard/new-users/day-over-day")
async def get_new_users_day_over_day(
    from_date: Optional[str] = Query(None, description="Start date (YYYY-MM-DD or ISO 8601)"),
    to_date: Optional[str] = Query(None, description="End date (YYYY-MM-DD or ISO 8601)"),
):
    """
    New user registrations – day over day comparison.

    With date range   → current  = [from_date, to_date]
                        previous = same-length window immediately before from_date
    Without date range → current  = today
                         previous = yesterday
    """
    logger.info("get_new_users_day_over_day: from_date=%s to_date=%s", from_date, to_date)
    users_col = get_users_collection()
    now = datetime.now(timezone.utc)

    if from_date or to_date:
        current_start = _parse_date(from_date) or now.replace(hour=0, minute=0, second=0, microsecond=0)
        current_end   = _parse_date(to_date, end_of_day=True) or now
        duration      = current_end - current_start
        prev_start    = current_start - duration - timedelta(seconds=1)
        prev_end      = current_start
        period_label  = {"current": f"{from_date} → {to_date}", "previous": f"prior {duration.days + 1} day(s)"}
    else:
        today_start   = now.replace(hour=0, minute=0, second=0, microsecond=0)
        current_start = today_start
        current_end   = now
        prev_start    = today_start - timedelta(days=1)
        prev_end      = today_start
        period_label  = {"current": "today", "previous": "yesterday"}

    try:
        current_count, prev_count = await asyncio.gather(
            users_col.count_documents(_period_filter(current_start, current_end)),
            users_col.count_documents(_period_filter(prev_start, prev_end)),
        )
    except Exception as e:
        logger.exception("get_new_users_day_over_day failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

    change = current_count - prev_count
    logger.info("day_over_day: current=%s previous=%s", current_count, prev_count)
    return {
        "success": True,
        "new_users": current_count,
        "current_period": current_count,
        "previous_period": prev_count,
        "period_label": period_label,
        "change": change,
        "change_pct": round((change / prev_count * 100), 1) if prev_count else None,
        "from_date": from_date,
        "to_date": to_date,
    }


@app.get("/admin/dashboard/new-users/week-over-week")
async def get_new_users_week_over_week(
    from_date: Optional[str] = Query(None, description="Start date (YYYY-MM-DD or ISO 8601)"),
    to_date: Optional[str] = Query(None, description="End date (YYYY-MM-DD or ISO 8601)"),
):
    """
    New user registrations – week over week comparison.

    With date range   → current  = [from_date, to_date]
                        previous = same-length window immediately before from_date
    Without date range → current  = this week (Mon–now)
                         previous = last week (Mon–Sun)
    """
    logger.info("get_new_users_week_over_week: from_date=%s to_date=%s", from_date, to_date)
    users_col = get_users_collection()
    now = datetime.now(timezone.utc)

    if from_date or to_date:
        current_start = _parse_date(from_date) or now.replace(hour=0, minute=0, second=0, microsecond=0)
        current_end   = _parse_date(to_date, end_of_day=True) or now
        duration      = current_end - current_start
        prev_start    = current_start - duration - timedelta(seconds=1)
        prev_end      = current_start
        period_label  = {"current": f"{from_date} → {to_date}", "previous": f"prior {duration.days + 1} day(s)"}
    else:
        today_start      = now.replace(hour=0, minute=0, second=0, microsecond=0)
        current_start    = today_start - timedelta(days=today_start.weekday())  # Monday
        current_end      = now
        prev_start       = current_start - timedelta(weeks=1)
        prev_end         = current_start
        period_label     = {"current": "this week", "previous": "last week"}

    try:
        current_count, prev_count = await asyncio.gather(
            users_col.count_documents(_period_filter(current_start, current_end)),
            users_col.count_documents(_period_filter(prev_start, prev_end)),
        )
    except Exception as e:
        logger.exception("get_new_users_week_over_week failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

    change = current_count - prev_count
    logger.info("week_over_week: current=%s previous=%s", current_count, prev_count)
    return {
        "success": True,
        "new_users": current_count,
        "current_period": current_count,
        "previous_period": prev_count,
        "period_label": period_label,
        "change": change,
        "change_pct": round((change / prev_count * 100), 1) if prev_count else None,
        "from_date": from_date,
        "to_date": to_date,
    }


@app.get("/admin/dashboard/new-users/month-over-month")
async def get_new_users_month_over_month(
    from_date: Optional[str] = Query(None, description="Start date (YYYY-MM-DD or ISO 8601)"),
    to_date: Optional[str] = Query(None, description="End date (YYYY-MM-DD or ISO 8601)"),
):
    """
    New user registrations – month over month comparison.

    With date range   → current  = [from_date, to_date]
                        previous = same-length window immediately before from_date
    Without date range → current  = this month (1st–now)
                         previous = last month (1st–last day)
    """
    logger.info("get_new_users_month_over_month: from_date=%s to_date=%s", from_date, to_date)
    users_col = get_users_collection()
    now = datetime.now(timezone.utc)

    if from_date or to_date:
        current_start = _parse_date(from_date) or now.replace(hour=0, minute=0, second=0, microsecond=0)
        current_end   = _parse_date(to_date, end_of_day=True) or now
        duration      = current_end - current_start
        prev_start    = current_start - duration - timedelta(seconds=1)
        prev_end      = current_start
        period_label  = {"current": f"{from_date} → {to_date}", "previous": f"prior {duration.days + 1} day(s)"}
    else:
        this_month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        current_start    = this_month_start
        current_end      = now
        if this_month_start.month == 1:
            prev_start = this_month_start.replace(year=this_month_start.year - 1, month=12)
        else:
            prev_start = this_month_start.replace(month=this_month_start.month - 1)
        prev_end      = this_month_start
        period_label  = {"current": "this month", "previous": "last month"}

    try:
        current_count, prev_count = await asyncio.gather(
            users_col.count_documents(_period_filter(current_start, current_end)),
            users_col.count_documents(_period_filter(prev_start, prev_end)),
        )
    except Exception as e:
        logger.exception("get_new_users_month_over_month failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))

    change = current_count - prev_count
    logger.info("month_over_month: current=%s previous=%s", current_count, prev_count)
    return {
        "success": True,
        "new_users": current_count,
        "current_period": current_count,
        "previous_period": prev_count,
        "period_label": period_label,
        "change": change,
        "change_pct": round((change / prev_count * 100), 1) if prev_count else None,
        "from_date": from_date,
        "to_date": to_date,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4. USER ACTIVITY OVER TIME  (cohort retention)
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/admin/dashboard/user-activity-over-time")
async def get_user_activity_over_time(
    from_date: Optional[str] = Query(None, description="Start date (YYYY-MM-DD or ISO 8601)"),
    to_date: Optional[str] = Query(None, description="End date (YYYY-MM-DD or ISO 8601)"),
):
    """
    Cohort retention analysis grouped by join month (createdAt month).
    Filtered by createdAt using from_date / to_date — only cohort months that fall
    within the selected date range are returned.

    For each cohort month it returns:
      - join_month          : "YYYY-MM"
      - total_users         : users who registered in that month
      - month_1_count       : of those users, how many were active within their first 30 days
      - month_1_pct         : month_1_count / total_users * 100
      - current_month_count : of those users, how many had lastActive in the current calendar month
      - current_month_pct   : current_month_count / total_users * 100
      - users               : list of {name, email} for the cohort (for "Show Users")

    Sorted newest cohort first.
    """
    logger.info("get_user_activity_over_time: from_date=%s to_date=%s", from_date, to_date)
    users_col = get_users_collection()
    now = datetime.now(timezone.utc)
    current_month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

    match_filter: Dict[str, Any] = _build_date_filter(from_date, to_date, field="createdAt")

    pipeline = [
        {"$match": match_filter},
        {
            "$group": {
                "_id": {
                    "$dateToString": {"format": "%Y-%m", "date": "$createdAt"}
                },
                "total_users": {"$sum": 1},
                "users": {
                    "$push": {
                        "name": "$name",
                        "email": "$email",
                        "createdAt": "$createdAt",
                        "lastActive": "$lastActive",
                    }
                },
            }
        },
        {"$sort": {"_id": -1}},
    ]

    try:
        cursor = users_col.aggregate(pipeline)
        cohorts = await cursor.to_list(length=None)
    except Exception as e:
        logger.exception("get_user_activity_over_time: aggregation failed: %s", e)
        raise HTTPException(status_code=500, detail=f"User activity over time failed: {str(e)}")

    data = []
    for cohort in cohorts:
        join_month = cohort["_id"]          # "YYYY-MM"
        total = cohort["total_users"]
        users_raw = cohort["users"]

        month_1_count = 0
        current_month_count = 0

        for u in users_raw:
            created = u.get("createdAt")
            last_active = u.get("lastActive")
            if not created or not last_active:
                continue
            # Ensure timezone-aware
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            if last_active.tzinfo is None:
                last_active = last_active.replace(tzinfo=timezone.utc)

            # Month 1: lastActive within 30 days of joining
            if last_active <= created + timedelta(days=30) and last_active >= created:
                month_1_count += 1

            # Current month: lastActive in current calendar month
            if last_active >= current_month_start:
                current_month_count += 1

        data.append({
            "join_month": join_month,
            "total_users": total,
            "month_1_count": month_1_count,
            "month_1_pct": round(month_1_count / total * 100, 1) if total else 0,
            "current_month_count": current_month_count,
            "current_month_pct": round(current_month_count / total * 100, 1) if total else 0,
            "users": [{"name": u.get("name"), "email": u.get("email")} for u in users_raw],
        })

    logger.info("get_user_activity_over_time: %s cohorts returned", len(data))
    return {
        "success": True,
        "total_cohorts": len(data),
        "current_month": now.strftime("%Y-%m"),
        "from_date": from_date,
        "to_date": to_date,
        "data": data,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 5. USERS LIST  (paginated, searchable)
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/admin/dashboard/users-list")
async def get_users_list(
    search: Optional[str] = Query(None, description="Search by name or email (partial match)"),
    from_date: Optional[str] = Query(None, description="Filter users registered OR updated in period – start date (YYYY-MM-DD)"),
    to_date: Optional[str] = Query(None, description="Filter users registered OR updated in period – end date (YYYY-MM-DD)"),
    page: int = Query(1, ge=1, description="Page number (1-based)"),
    limit: int = Query(10, ge=1, le=100, description="Results per page"),
    sort_by: str = Query("lastActive", description="Sort field: lastActive | createdAt | totalSessions | name"),
    sort_order: str = Query("desc", description="Sort direction: asc | desc"),
):
    """
    Paginated users list with query counts per user.

    Columns returned (matches the dashboard table):
      - name, email
      - totalSessions   (from users collection)
      - queries_count   (count of chats for this user)
      - avg_per_session (queries_count / totalSessions, rounded to 1 dp)
      - lastActive      (ISO string)
      - status
      - createdAt

    Supports:
      - search    : case-insensitive partial match on name OR email
      - from_date / to_date : filter on lastActive
      - page / limit        : pagination
      - sort_by / sort_order: column sorting
    """
    logger.info(
        "get_users_list: search=%s from_date=%s to_date=%s page=%s limit=%s sort=%s %s",
        search, from_date, to_date, page, limit, sort_by, sort_order,
    )

    users_col = get_users_collection()
    chats_col = get_chats_collection()
    rooms_col = get_rooms_collection()

    # ── Build match filter ─────────────────────────────────────────────────
    match_filter: Dict[str, Any] = {}

    if search and search.strip():
        pattern = {"$regex": search.strip(), "$options": "i"}
        match_filter["$or"] = [{"name": pattern}, {"email": pattern}]

    # Same logic as total_users: match users registered (createdAt) OR modified (updatedAt)
    # in the given period so this list always matches the total_users count.
    date_filter = _build_users_date_filter(from_date, to_date)
    if date_filter:
        if "$or" in match_filter and "$or" in date_filter:
            # Combine both $or conditions under $and so neither overwrites the other
            match_filter = {"$and": [match_filter, date_filter]}
        else:
            match_filter.update(date_filter)

    # ── Sort direction ──────────────────────────────────────────────────────
    ALLOWED_SORT_FIELDS = {"lastActive", "createdAt", "totalSessions", "name", "email"}
    sort_field = sort_by if sort_by in ALLOWED_SORT_FIELDS else "lastActive"
    sort_dir = -1 if sort_order.lower() == "desc" else 1

    skip = (page - 1) * limit

    # ── Fetch total count + paginated users concurrently ───────────────────
    _projection = {"_id": 1, "name": 1, "email": 1,
                   "updatedAt": 1, "status": 1, "createdAt": 1}

    async def _fetch_users():
        return await users_col.find(match_filter, _projection) \
            .sort(sort_field, sort_dir).skip(skip).limit(limit).to_list(length=limit)

    try:
        total, users_cursor = await asyncio.gather(
            users_col.count_documents(match_filter),
            _fetch_users(),
        )
    except Exception as e:
        logger.exception("get_users_list: users query failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Users list query failed: {str(e)}")

    if not users_cursor:
        return {
            "success": True,
            "total": 0,
            "page": page,
            "limit": limit,
            "total_pages": 0,
            "data": [],
        }

    # ── user _id list (as strings — rooms and chats both store userId as string) ──
    user_ids_str = [str(u["_id"]) for u in users_cursor]

    # ── Fetch session counts (rooms) + query counts (chats) in parallel ────
    async def _count_rooms():
        pipeline = [
            {"$match": {"userId": {"$in": user_ids_str}, "deleted": {"$ne": True}}},
            {"$group": {"_id": "$userId", "count": {"$sum": 1}}},
        ]
        results = await rooms_col.aggregate(pipeline).to_list(length=None)
        return {r["_id"]: r["count"] for r in results}

    async def _count_chats():
        pipeline = [
            {"$match": {"userId": {"$in": user_ids_str}, "deleted": {"$ne": True}}},
            {"$group": {"_id": "$userId", "count": {"$sum": 1}}},
        ]
        results = await chats_col.aggregate(pipeline).to_list(length=None)
        return {r["_id"]: r["count"] for r in results}

    try:
        sessions_by_user, queries_by_user = await asyncio.gather(
            _count_rooms(),
            _count_chats(),
        )
    except Exception as e:
        logger.warning("get_users_list: rooms/chat aggregation failed: %s", e)
        sessions_by_user, queries_by_user = {}, {}

    # ── Build response rows ────────────────────────────────────────────────
    rows = []
    for u in users_cursor:
        uid = str(u["_id"])
        sessions = sessions_by_user.get(uid, 0)
        queries  = queries_by_user.get(uid, 0)
        last_active = u.get("updatedAt")        # updatedAt used as last active
        created_at  = u.get("createdAt")

        rows.append({
            "id": uid,
            "name": u.get("name") or "",
            "email": u.get("email") or "",
            "status": u.get("status") or "offline",
            "sessions": sessions,
            "queries": queries,
            "avg_per_session": round(queries / sessions, 1) if sessions else 0,
            "last_active": last_active.strftime("%d %b %Y") if isinstance(last_active, datetime) else last_active,
            "created_at": created_at.isoformat() if isinstance(created_at, datetime) else created_at,
        })

    total_pages = max(1, (total + limit - 1) // limit)
    logger.info("get_users_list: total=%s page=%s/%s returned=%s", total, page, total_pages, len(rows))

    return {
        "success": True,
        "total": total,
        "page": page,
        "limit": limit,
        "total_pages": total_pages,
        "data": rows,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 6. EXPORT CSV  –  all dashboard sections in one file
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/admin/dashboard/export-csv")
async def export_dashboard_csv(
    from_date: Optional[str] = Query(None, description="Start date (YYYY-MM-DD or ISO 8601)"),
    to_date: Optional[str] = Query(None, description="End date (YYYY-MM-DD or ISO 8601)"),
):
    """
    Export every dashboard section as a single CSV file, each section separated
    by a blank row and a bold section header row.

    Sections exported:
      1. Summary Stats
      2. Prompt Activity by Time of Day
      3. Active Users by Date
      4. New Users Comparison (Day / Week / Month)
      5. User Activity Over Time (cohort)
      6. Users List
    """
    logger.info("export_dashboard_csv: from_date=%s to_date=%s", from_date, to_date)

    users_col = get_users_collection()
    chats_col = get_chats_collection()
    rooms_col = get_rooms_collection()
    now       = datetime.now(timezone.utc)

    output = io.StringIO()
    w      = csv.writer(output)

    def section(title: str):
        """Write a blank separator row then a section title row."""
        w.writerow([])
        w.writerow([f"=== {title} ==="])

    def fmt_date(dt) -> str:
        if isinstance(dt, datetime):
            return dt.strftime("%d %b %Y")
        return dt or ""

    # ── 1. SUMMARY STATS ──────────────────────────────────────────────────
    section("SUMMARY STATS")
    users_filter  = _build_users_date_filter(from_date, to_date)
    active_filter = _build_users_date_filter(from_date, to_date, online_only=True)
    chats_filter  = _build_date_filter(from_date, to_date, field="createdAt")

    try:
        total_users, active_users, total_queries = await asyncio.gather(
            users_col.count_documents(users_filter),
            users_col.count_documents(active_filter),
            chats_col.count_documents(chats_filter),
        )
    except Exception as e:
        total_users = active_users = total_queries = "N/A"

    w.writerow(["Metric", "Value"])
    w.writerow(["Total Users",          total_users])
    w.writerow(["Current Active Users", active_users])
    w.writerow(["Total Queries",        total_queries])
    w.writerow(["Date Range",           f"{from_date or 'All time'} → {to_date or 'All time'}"])

    # ── 2. PROMPT ACTIVITY BY TIME OF DAY ────────────────────────────────
    section("PROMPT ACTIVITY BY TIME OF DAY")
    w.writerow(["Hour", "Hour Label", "Total Queries", "Successful Queries"])
    try:
        hour_filter: Dict[str, Any] = _build_date_filter(from_date, to_date, field="createdAt")
        hour_filter["deleted"] = {"$ne": True}
        hour_pipeline = [
            {"$match": hour_filter},
            {"$group": {
                "_id": {"$hour": "$createdAt"},
                "total": {"$sum": 1},
                "successful": {"$sum": {"$cond": [
                    {"$and": [{"$ifNull": ["$answer", False]},
                              {"$gt": [{"$strLenCP": {"$ifNull": ["$answer", ""]}}, 0]}]},
                    1, 0,
                ]}},
            }},
            {"$sort": {"_id": 1}},
        ]
        hour_results = await chats_col.aggregate(hour_pipeline).to_list(length=24)
        hour_map = {r["_id"]: r for r in hour_results}
        for h in range(24):
            r = hour_map.get(h, {})
            w.writerow([h, f"{h:02d}:00", r.get("total", 0), r.get("successful", 0)])
    except Exception as e:
        w.writerow(["Error", str(e)])

    # ── 3. ACTIVE USERS BY DATE ───────────────────────────────────────────
    section("ACTIVE USERS BY DATE")
    w.writerow(["Date", "Active User Count", "Users (name | email)"])
    try:
        date_match = _build_date_filter(from_date, to_date, field="updatedAt")
        date_pipeline = [
            {"$match": date_match},
            {"$group": {
                "_id": {"$dateToString": {"format": "%Y-%m-%d", "date": "$updatedAt"}},
                "count": {"$sum": 1},
                "users": {"$push": {"name": "$name", "email": "$email"}},
            }},
            {"$sort": {"_id": -1}},
        ]
        date_results = await users_col.aggregate(date_pipeline).to_list(length=None)
        for r in date_results:
            if not r["_id"]:
                continue
            users_str = "  |  ".join(
                f"{u.get('name','') or ''} ({u.get('email','') or ''})"
                for u in r["users"]
            )
            w.writerow([r["_id"], r["count"], users_str])
    except Exception as e:
        w.writerow(["Error", str(e)])

    # ── 4. NEW USERS COMPARISON ───────────────────────────────────────────
    section("NEW USERS COMPARISON")
    w.writerow(["Period Type", "Current Period", "Current Count", "Previous Period", "Previous Count", "Change", "Change %"])

    async def _new_users_range(start: datetime, end: datetime) -> int:
        return await users_col.count_documents({"createdAt": {"$gte": start, "$lt": end}})

    try:
        today_start      = now.replace(hour=0, minute=0, second=0, microsecond=0)
        this_week_start  = today_start - timedelta(days=today_start.weekday())
        this_month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        if this_month_start.month == 1:
            last_month_start = this_month_start.replace(year=this_month_start.year - 1, month=12)
        else:
            last_month_start = this_month_start.replace(month=this_month_start.month - 1)

        (d_cur, d_prev, w_cur, w_prev, m_cur, m_prev) = await asyncio.gather(
            _new_users_range(today_start, now),
            _new_users_range(today_start - timedelta(days=1), today_start),
            _new_users_range(this_week_start, now),
            _new_users_range(this_week_start - timedelta(weeks=1), this_week_start),
            _new_users_range(this_month_start, now),
            _new_users_range(last_month_start, this_month_start),
        )

        for label, cur, prev, cur_lbl, prev_lbl in [
            ("Day over Day",    d_cur, d_prev, "Today",      "Yesterday"),
            ("Week over Week",  w_cur, w_prev, "This Week",  "Last Week"),
            ("Month over Month",m_cur, m_prev, "This Month", "Last Month"),
        ]:
            chg     = cur - prev
            chg_pct = f"{round(chg / prev * 100, 1)}%" if prev else "N/A"
            w.writerow([label, cur_lbl, cur, prev_lbl, prev, chg, chg_pct])
    except Exception as e:
        w.writerow(["Error", str(e)])

    # ── 5. USER ACTIVITY OVER TIME (cohort) ───────────────────────────────
    section("USER ACTIVITY OVER TIME (COHORT RETENTION)")
    w.writerow(["Join Month", "Total Users", "Month 1 Count", "Month 1 %",
                "Current Month Count", "Current Month %"])
    try:
        cohort_filter    = _build_date_filter(from_date, to_date, field="createdAt")
        current_month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        cohort_pipeline  = [
            {"$match": cohort_filter},
            {"$group": {
                "_id": {"$dateToString": {"format": "%Y-%m", "date": "$createdAt"}},
                "total_users": {"$sum": 1},
                "users": {"$push": {"createdAt": "$createdAt", "lastActive": "$lastActive"}},
            }},
            {"$sort": {"_id": -1}},
        ]
        cohort_results = await users_col.aggregate(cohort_pipeline).to_list(length=None)
        for cohort in cohort_results:
            total = cohort["total_users"]
            m1 = cm = 0
            for u in cohort["users"]:
                created     = u.get("createdAt")
                last_active = u.get("lastActive")
                if not created or not last_active:
                    continue
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                if last_active.tzinfo is None:
                    last_active = last_active.replace(tzinfo=timezone.utc)
                if created <= last_active <= created + timedelta(days=30):
                    m1 += 1
                if last_active >= current_month_start:
                    cm += 1
            w.writerow([
                cohort["_id"], total,
                m1, f"{round(m1/total*100,1)}%" if total else "0%",
                cm, f"{round(cm/total*100,1)}%" if total else "0%",
            ])
    except Exception as e:
        w.writerow(["Error", str(e)])

    # ── 6. USERS LIST ─────────────────────────────────────────────────────
    section("USERS LIST")
    w.writerow(["Name", "Email", "Status", "Sessions", "Queries",
                "Avg/Session", "Last Active", "Registered On"])
    try:
        ul_filter   = _build_users_date_filter(from_date, to_date)
        ul_proj     = {"_id": 1, "name": 1, "email": 1, "updatedAt": 1,
                       "status": 1, "createdAt": 1}
        all_users   = await users_col.find(ul_filter, ul_proj) \
                          .sort("updatedAt", -1).to_list(length=None)
        ul_ids      = [str(u["_id"]) for u in all_users]

        async def _rooms_all():
            res = await rooms_col.aggregate([
                {"$match": {"userId": {"$in": ul_ids}, "deleted": {"$ne": True}}},
                {"$group": {"_id": "$userId", "count": {"$sum": 1}}},
            ]).to_list(length=None)
            return {r["_id"]: r["count"] for r in res}

        async def _chats_all():
            res = await chats_col.aggregate([
                {"$match": {"userId": {"$in": ul_ids}, "deleted": {"$ne": True}}},
                {"$group": {"_id": "$userId", "count": {"$sum": 1}}},
            ]).to_list(length=None)
            return {r["_id"]: r["count"] for r in res}

        sess_map, qry_map = await asyncio.gather(_rooms_all(), _chats_all())

        for u in all_users:
            uid  = str(u["_id"])
            sess = sess_map.get(uid, 0)
            qry  = qry_map.get(uid, 0)
            w.writerow([
                u.get("name") or "",
                u.get("email") or "",
                u.get("status") or "offline",
                sess,
                qry,
                round(qry / sess, 1) if sess else 0,
                fmt_date(u.get("updatedAt")),
                fmt_date(u.get("createdAt")),
            ])
    except Exception as e:
        w.writerow(["Error", str(e)])

    # ── Build filename ─────────────────────────────────────────────────────
    if from_date and to_date:
        filename = f"dashboard_{from_date}_to_{to_date}.csv"
    elif from_date:
        filename = f"dashboard_from_{from_date}.csv"
    elif to_date:
        filename = f"dashboard_to_{to_date}.csv"
    else:
        filename = f"dashboard_all_{now.strftime('%Y%m%d')}.csv"

    output.seek(0)
    logger.info("export_dashboard_csv: done → %s", filename)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )
