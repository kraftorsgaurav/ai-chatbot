from fastapi import FastAPI
import uvicorn
import general
import tax
import journal
import vendor
import accoutant
import code
import pdf_to_csv
from rag_system import hr_policy
import prompt_generation
from rag_system import numera_faq_fixed
import search
import admin_panel.dashboard
import admin_panel.users
import admin_panel.prompts
from logging_config import get_logger, set_session_id

app = FastAPI(title="EVA Unified API Gateway")

logger = get_logger("main")

from uuid import uuid4
from fastapi import Request

@app.middleware("http")
async def set_session_middleware(request: Request, call_next):
    # Use header if provided, else generate new UUID
    sid = request.headers.get("X-session_id") or str(uuid4())
    set_session_id(sid)
    logger.debug(f"Session ID set: {sid}")
    response = await call_next(request)
    return response

@app.get("/")
async def health():
    logger.info("Health check endpoint called")
    return {"status": "All EVA services are live 🚀"}

# 🔥 INCLUDE ROUTERS (NOT MOUNT)
app.include_router(general.app.router)
app.include_router(tax.app.router)
app.include_router(journal.app.router)
app.include_router(vendor.app.router)
app.include_router(accoutant.app.router)
app.include_router(code.app.router)
app.include_router(pdf_to_csv.app.router)
app.include_router(hr_policy.app.router)
app.include_router(prompt_generation.app.router)
app.include_router(numera_faq_fixed.app.router)
app.include_router(search.app.router)
app.include_router(admin_panel.dashboard.app.router)
app.include_router(admin_panel.users.app.router)
app.include_router(admin_panel.prompts.app.router)

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=7000, reload=True)
