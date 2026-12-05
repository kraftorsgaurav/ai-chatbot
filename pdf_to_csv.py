# import os
# import logging
# from uuid import uuid4
# from typing import Dict, Optional

# from fastapi import FastAPI, HTTPException, UploadFile, File, Form
# from fastapi.responses import FileResponse
# from pydantic import BaseModel, Field
# from dotenv import load_dotenv

# import pandas as pd
# import camelot
# import csv
# from fastapi import Request


# # -------------------- SETUP --------------------
# load_dotenv()

# logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
# logger = logging.getLogger(__name__)
# logger.info("Starting Camelot PDF-to-CSV API")

# app = FastAPI(title="Camelot PDF-to-CSV API", version="1.0.0")

# BASE_DIR = "temp_files"
# os.makedirs(BASE_DIR, exist_ok=True)
# logger.info(f"Temporary file directory: {BASE_DIR}")

# # -------------------- SESSION --------------------
# class SessionState(BaseModel):
#     history: list = Field(default_factory=list)

# session_data: Dict[str, SessionState] = {}

# # -------------------- PDF HELPERS --------------------
# def tables_pdf_to_csv(pdf_path: str, csv_path: str):
#     """
#     Extract tables using Camelot and save as CSV
#     """
#     logger.info(f"Processing PDF with Camelot: {pdf_path}")

#     # Use lattice mode for PDFs with lines
#     tables = camelot.read_pdf(
#         pdf_path,
#         pages="all",
#         flavor="stream",
#         row_tol=5,
#         column_tol=5,
#         split_text=True,
#         strip_text="\n\t"
#     )


#     if len(tables) == 0:
#         # fallback: try stream mode (for PDFs without lines)
#         tables = camelot.read_pdf(pdf_path, pages='all', flavor='stream', strip_text='\n')

#     if len(tables) == 0:
#         logger.error("No tables found in PDF")
#         raise HTTPException(status_code=400, detail="No tables found in PDF")

#     logger.info(f"Found {len(tables)} tables")

#     # Concatenate all tables vertically
#     df_list = []
#     for i, table in enumerate(tables, start=1):
#         df = table.df  # Camelot returns DataFrame
#         # Clean empty rows if any
#         df = df.dropna(how='all')
#         df_list.append(df)
#         logger.info(f"Table {i} processed, shape: {df.shape}")

#     final_df = pd.concat(df_list, ignore_index=True, sort=False)
#     print(final_df)
#     # Save CSV
#     final_df.to_csv(csv_path, index=False, header=False, quoting=csv.QUOTE_ALL, lineterminator='\n')
#     logger.info(f"PDF successfully converted to CSV → {csv_path}")

# # -------------------- API --------------------
# @app.post("/pdf-to-csv")
# async def convert_pdf(
#     request: Request,
#     file: UploadFile = File(...),
#     session_id: Optional[str] = Form(None)
# ):
#     logger.info(f"Received file: {file.filename}, session_id: {session_id}")

#     if not file.filename.endswith(".pdf"):
#         raise HTTPException(status_code=400, detail="Only PDF allowed")

#     if not session_id:
#         session_id = str(uuid4())
#     if session_id not in session_data:
#         session_data[session_id] = SessionState()

#     file_id = str(uuid4())
#     pdf_path = f"{BASE_DIR}/{file_id}.pdf"
#     csv_path = f"{BASE_DIR}/{file_id}.csv"

#     with open(pdf_path, "wb") as f:
#         f.write(await file.read())

#     try:
#         tables_pdf_to_csv(pdf_path, csv_path)
#     except Exception as e:
#         logger.error(f"PDF to CSV conversion failed: {e}")
#         raise HTTPException(status_code=500, detail="PDF conversion failed")

#     # Full URL
#     download_url = f"{request.base_url}download/{file_id}"

#     return {
#         "session_id": session_id,
#         "csv_download_url": download_url
#     }


# # -------------------- DOWNLOAD ENDPOINT --------------------
# @app.get("/download/{file_id}")
# async def download_csv(file_id: str):
#     csv_path = f"{BASE_DIR}/{file_id}.csv"
#     if not os.path.exists(csv_path):
#         raise HTTPException(status_code=404, detail="CSV not found")
#     return FileResponse(csv_path, filename="output.csv", media_type="text/csv")

# # -------------------- SERVER --------------------
# if __name__ == "__main__":
#     import uvicorn
#     uvicorn.run(app, host="0.0.0.0", port=7001)


import os
import logging
from uuid import uuid4
from typing import Dict, Optional

from dotenv import load_dotenv
from openai import AsyncOpenAI
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import FileResponse
from logging_config import get_logger, set_session_id, log_request, log_response
from pydantic import BaseModel, Field

import pandas as pd
import camelot
import csv
import re
from PyPDF2 import PdfReader
import subprocess

# -------------------- SETUP --------------------
load_dotenv()
openai_client: Optional[AsyncOpenAI] = None
if os.getenv("OPENAI_API_KEY"):
    openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI(title="Camelot PDF-to-CSV API", version="1.0.0")

BASE_DIR = "temp_files"
os.makedirs(BASE_DIR, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = get_logger("pdf_to_csv")
logger.info(f"Temporary file directory: {BASE_DIR}")

# -------------------- SESSION --------------------
class SessionState(BaseModel):
    history: list = Field(default_factory=list)

class StandardResponse(BaseModel):
    success: bool
    message: str
    content: Dict
    session_id: str
    topic_analysis: Dict
    updated_history: list

session_data: Dict[str, SessionState] = {}
# file_id -> original PDF filename (for download filename)
file_id_to_original_name: Dict[str, str] = {}

# -------------------- GREETING DETECTION (LLM-generated response for hi/hello) --------------------
PDF_GREETING_FALLBACK = (
    "Hello! I'm here to help convert PDF tables to CSV. Upload your PDF and I'll convert it to CSV for you!"
)

_GREETING_SYSTEM = "You are a friendly assistant. The user just said a greeting (e.g. hi, hello, hey). Reply in 1-2 short sentences: greet them back and briefly say what you can help with. Be warm and concise. No lists, no code, no markdown."

_GREETING_DETECT_PROMPT = "You are a classifier. Does the following user message contain ONLY a greeting or small talk (e.g. hi, hello, hey, good morning, how are you) with no specific question, request, or task? Reply with exactly one word: YES or NO."


async def _is_greeting_llm_async(text: str) -> bool:
    """Use LLM to detect if message is only a greeting. Falls back to rule-based _is_greeting on failure or if no API key."""
    if not text or not text.strip():
        return False
    if not openai_client:
        return _is_greeting(text)
    try:
        response = await openai_client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            max_tokens=10,
            messages=[
                {"role": "system", "content": _GREETING_DETECT_PROMPT},
                {"role": "user", "content": f"User message: {text.strip()}"},
            ],
        )
        reply = (response.choices[0].message.content or "").strip().lower()
        return "yes" in reply
    except Exception:
        return _is_greeting(text)


async def _get_greeting_response_async(service_context: str, user_message: str) -> str:
    """Ask LLM for a short greeting reply. Falls back to static message on failure or if no API key."""
    if not openai_client:
        return PDF_GREETING_FALLBACK
    try:
        response = await openai_client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.7,
            max_tokens=150,
            messages=[
                {"role": "system", "content": f"{_GREETING_SYSTEM}\n\nYour role: {service_context}"},
                {"role": "user", "content": f"User said: {user_message}"},
            ],
        )
        text = (response.choices[0].message.content or "").strip()
        return text if text else PDF_GREETING_FALLBACK
    except Exception:
        return PDF_GREETING_FALLBACK


def _normalize_repeated_chars(s: str) -> str:
    """Collapse repeated letters so 'hiiii' -> 'hi'."""
    return re.sub(r"(.)\1+", r"\1", s)


def _is_greeting(text: str) -> bool:
    """True if the query looks like a greeting (hi, hello, etc.) with no real question."""
    if not text or not text.strip():
        return False
    t = text.strip().lower()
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


def extract_pages_from_query(query: Optional[str]) -> str:
    if not query:
        return "all"

    query = query.lower()

    match = re.search(r"from\s+(?:page\s+)?(\d+)\s*(?:to|-)\s*(\d+)", query)
    if match:
        return f"{match.group(1)}-{match.group(2)}"

    match = re.search(r"pages?\s+(\d+)\s*-\s*(\d+)", query)
    if match:
        return f"{match.group(1)}-{match.group(2)}"

    match = re.search(r"pages?\s+([\d,\s]+)", query)
    if match:
        return match.group(1).replace(" ", "")

    match = re.search(r"page\s+(\d+)", query)
    if match:
        return match.group(1)

    return "all"


# -------------------- PDF TYPE CHECK --------------------
def is_text_based(pdf_path: str) -> bool:
    """Detect if PDF has extractable text"""
    try:
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            if page.extract_text():
                return True
        return False
    except Exception:
        return False
    
# -------------------- OCR USING OCRMyPDF --------------------
def run_ocr(pdf_path: str) -> str:
    """
    Convert scanned PDF → searchable PDF (TEXT LAYER)
    Output remains a PDF (not image)
    """
    ocr_pdf = pdf_path.replace(".pdf", "_ocr.pdf")

    logger.info("Running OCRMyPDF on scanned document")

    subprocess.run(
        [
            "ocrmypdf",
            "--force-ocr",
            # "--deskew",
            # "--clean",
            # "--optimize", "3",
            "--optimize", "0",
            pdf_path,
            ocr_pdf
        ],
        check=True
    )

    return ocr_pdf

# -------------------- PDF HELPER --------------------
def tables_pdf_to_csv(pdf_path: str, csv_path: str, pages: str = "all"):
    """
    Extract tables using Camelot and save as CSV
    """
    logger.info(f"Processing PDF with Camelot: {pdf_path}")

    # 🔹 Step 1: OCR if scanned
    if not is_text_based(pdf_path):
        logger.info("Scanned PDF detected → converting to searchable PDF")
        pdf_path = run_ocr(pdf_path)
    else:
        logger.info("Text-based PDF detected → skipping OCR")

    tables = camelot.read_pdf(
        pdf_path,
        pages=pages,
        flavor="stream",
        row_tol=5,
        column_tol=5,
        split_text=True,
        strip_text="\n\t"
    )

    if len(tables) == 0:
        tables = camelot.read_pdf(pdf_path, pages="all", flavor="stream", strip_text="\n")

    if len(tables) == 0:
        logger.error("No tables found in PDF")
        raise HTTPException(status_code=400, detail="No tables found in PDF")

    logger.info(f"Found {len(tables)} tables")

    df_list = []
    for i, table in enumerate(tables, start=1):
        df = table.df.dropna(how="all")
        print(df)
        df_list.append(df)
        logger.info(f"Table {i} processed, shape: {df.shape}")

    final_df = pd.concat(df_list, ignore_index=True, sort=False)
    # print(final_df)
    final_df.to_csv(csv_path, index=False, header=False, quoting=csv.QUOTE_ALL, lineterminator="\n")
    logger.info(f"PDF successfully converted to CSV → {csv_path}")
    return len(tables)

def extract_output_format(query: Optional[str]) -> str:
    if not query:
        return "csv"

    q = query.lower()

    if re.search(r"\bexcel\b|\bxlsx\b", q):
        return "excel"

    if re.search(r"\bcsv\b", q):
        return "csv"

    if re.search(r"\b(docx?|pptx?|word|json|text|txt|image|png|jpg)\b", q):
        return "unsupported"

    return "csv"


# -------------------- PDF-TO-CSV ENDPOINT --------------------
@app.post("/pdf-to-csv", response_model=StandardResponse)
async def convert_pdf(
    request: Request,
    file: Optional[UploadFile] = File(None),
    query: Optional[str] = Form(None),
    session_id: Optional[str] = Form(None)
):
    try:
        session_id = session_id or str(uuid4())
        set_session_id(session_id)
        if session_id not in session_data:
            session_data[session_id] = SessionState()

        # No PDF uploaded: if user sent a greeting (e.g. "hi"), return LLM-generated friendly intro
        has_file = file and (file.filename or "").strip()
        if not has_file:
            if query and await _is_greeting_llm_async(query):
                log_request(logger, "POST /pdf-to-csv", {"query": (query or "")[:200], "session_id": session_id, "no_file": True}, session_id)
                greeting_content = await _get_greeting_response_async(
                    "PDF to CSV converter. You help users convert PDF tables to CSV (or Excel). They can upload a PDF and optionally specify pages or output format.",
                    query or "",
                )
                log_response(logger, "POST /pdf-to-csv", {"success": True, "greeting": True, "session_id": session_id}, session_id)
                return StandardResponse(
                    success=True,
                    message=greeting_content,
                    content={"chatbot_response": greeting_content},
                    session_id=session_id,
                    topic_analysis={},
                    updated_history=session_data[session_id].history
                )
            raise HTTPException(status_code=400, detail="Please upload a PDF file to convert.")

        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF allowed")

        log_request(logger, "POST /pdf-to-csv", {
            "filename": file.filename, "query": (query or "")[:200], "session_id": session_id,
        }, session_id)
        session = session_data[session_id]

        output_format = extract_output_format(query)

        if output_format == "unsupported":
            raise HTTPException(
                status_code=400,
                detail="Oops! At the moment, we can convert PDF files only into CSV format. Thanks for understanding!"
            )

        # Save uploaded PDF
        file_id = str(uuid4())
        pdf_path = f"{BASE_DIR}/{file_id}.pdf"
        csv_path = f"{BASE_DIR}/{file_id}.csv"
        file_id_to_original_name[file_id] = file.filename or "document.pdf"
        with open(pdf_path, "wb") as f:
            f.write(await file.read())

        # Convert PDF to CSV
        pages = extract_pages_from_query(query)   # ← ADD THIS

        # Extract tables
        try:
            table_count = tables_pdf_to_csv(pdf_path, csv_path, pages)
        except HTTPException:
            raise
        except Exception as e:
            logger.exception("PDF processing failed")
            raise HTTPException(status_code=500, detail=str(e))

        topic_analysis = {
            "pages_processed": pages,
            "tables_extracted": table_count
        }

        download_url = f"{request.base_url}download/{file_id}"

        # Update session history
        history_entry = f"Uploaded PDF: {file.filename}, CSV: {csv_path}"
        session.history.append(history_entry)
        if len(session.history) > 5:
            session.history.pop(0)

        content = {"csv_download_url": download_url}
        message = "PDF successfully converted to CSV"
        if query and await _is_greeting_llm_async(query):
            greeting_content = await _get_greeting_response_async(
                "PDF to CSV converter. You help users convert PDF tables to CSV (or Excel).",
                query or "",
            )
            content["chatbot_response"] = greeting_content
            message = greeting_content

        log_response(logger, "POST /pdf-to-csv", {
            "success": True, "session_id": session_id, "csv_download_url": download_url,
            "tables_extracted": table_count, "pages_processed": pages,
        }, session_id)
        return StandardResponse(
            success=True,
            message=message,
            content=content,
            session_id=session_id,
            topic_analysis=topic_analysis,
            updated_history=session.history
        )

    except Exception as e:
        logger.error(f"[OUTPUT] endpoint=POST /pdf-to-csv | error={str(e)}")
        err_msg = f"PDF conversion failed. {e.detail}" if isinstance(e, HTTPException) and getattr(e, "detail", None) else f"PDF conversion failed: {str(e)}"
        return StandardResponse(
            success=False,
            message=err_msg,
            content={},
            session_id=session_id or "unknown",
            topic_analysis={},
            updated_history=session_data[session_id].history if session_id in session_data else []
        )

# -------------------- DOWNLOAD ENDPOINT --------------------
def _safe_download_filename(original: str, extension: str = ".csv") -> str:
    """Derive safe download filename from original (e.g. report.pdf -> report.csv)."""
    base = os.path.splitext(original or "document")[0]
    base = re.sub(r'[^\w\s\-\.]', "_", base).strip() or "output"
    return base[:200] + extension


@app.get("/download/{file_id}")
async def download_csv(file_id: str):
    csv_path = f"{BASE_DIR}/{file_id}.csv"
    if not os.path.exists(csv_path):
        raise HTTPException(status_code=404, detail="CSV not found")
    original_name = file_id_to_original_name.get(file_id)
    filename = _safe_download_filename(original_name)
    return FileResponse(csv_path, filename=filename, media_type="text/csv")

