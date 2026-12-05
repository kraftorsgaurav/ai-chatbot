import openai 
from openai import AsyncOpenAI
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import FileResponse
from urllib.parse import quote
from pydantic import BaseModel, Field, field_validator
import os
from dotenv import load_dotenv
from datetime import datetime
import logging
import asyncio
from uuid import uuid4
import gensim
from gensim import corpora
from gensim.models import LdaModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from typing import Literal, Optional, List, Dict
import uvicorn
import requests
from claude_engine import claude_client
from anthropic import RateLimitError, APIError, APITimeoutError
import time
from gemini_engine import gemini_client, ENABLE_GEMINI
from google.api_core.exceptions import ResourceExhausted, DeadlineExceeded, GoogleAPIError
import re
import json
import base64
from io import BytesIO
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
import requests

# Shared file + RAG for attachments (PDF, image, DOCX, TXT). Independent of rag_system.
from file_rag import process_uploaded_file as file_rag_process_upload, get_context_for_query as file_rag_get_context
from document_generator import (
    wants_document_download,
    generate_and_save_document,
    get_document_path,
    format_chatbot_response_for_document,
)

# Load environment variables
load_dotenv()

# Configure logging (use central config for datetime + session_id)
from logging_config import get_logger, set_session_id, log_request, log_response
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = get_logger("general")

# Initialize PIL availability check
if not PIL_AVAILABLE:
    logger.warning("PIL/Pillow not available. Image editing features may be limited.")

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Validate API key
if not client.api_key:
    raise ValueError("OPENAI_API_KEY is not set in the environment variables.")

logging.info("API key loaded successfully.")

# Initialize FastAPI
app = FastAPI(
    title="EVA Helper - myStartUpCFO",
    description="An AI assistant ",
    version="1.0.0"
)

BASE_URL = os.getenv("BASE_URL")
logger.info(f"Base URL configured: {BASE_URL}")


def _get_base_url_for_request(request: Optional[Request] = None) -> str:
    """Always return BASE_URL for download links."""
    return BASE_URL

# Create directory for storing images locally
IMAGE_STORAGE_DIR = "generated_images"
os.makedirs(IMAGE_STORAGE_DIR, exist_ok=True)
logger.info(f"Image storage directory: {IMAGE_STORAGE_DIR}")

# Temp directory for attachment uploads (file_rag)
ATTACHMENT_TEMP_DIR = "temp_files"
os.makedirs(ATTACHMENT_TEMP_DIR, exist_ok=True)

# Data Models
class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = Field(default_factory=lambda: str(uuid4()))
    provider: Optional[Literal["gpt", "claude", "gemini", "google"]] = None
    instant_thinking: Optional[bool] = False
    deep_research: Optional[bool] = False
    use_web_search: Optional[bool] = False
    image_mode: Optional[Literal["generate", "edit", "query"]] = None  # Image operation mode
    image_url: Optional[str] = None  # URL of image for edit/query operations
    image_prompt: Optional[str] = None  # Additional prompt for image edit

    @field_validator("provider", mode="before")
    def validate_provider(cls, v):
        if v is None or str(v).strip() == "":
            return None   # 🔥 IMPORTANT
        if v not in ["gpt", "claude", "gemini", "google"]:
            raise ValueError("provider must be gpt / claude / gemini / google")
        return v
    
class SessionState(BaseModel):
    history: List[str] = Field(default_factory=list)
    context: str = ""
    last_response: str = ""
    image_gallery: List[Dict] = Field(default_factory=list)  # Store generated/uploaded images
    current_image: Optional[str] = None  # Currently selected image for edit/query
    last_attachment_file_id: Optional[str] = None  # file_rag: so next query in same session can use same doc

class StandardResponse(BaseModel):
    success: bool
    message: str
    content: Dict
    session_id: str
    topic_analysis: Dict
    updated_history: List[str]

# Session storage
session_data: Dict[str, SessionState] = {}


def _build_query_with_attachment(
    query: str,
    attachment_context: Optional[str] = None,
    attachment_summary: Optional[str] = None,
) -> str:
    """Single place to build 'Current Query' with optional attachment context (used by all prompt functions)."""
    if not attachment_context and not attachment_summary:
        return query
    parts = []
    if attachment_context and attachment_context.strip():
        parts.append(f"Attached document (relevant excerpts):\n{attachment_context.strip()}")
    if attachment_summary and attachment_summary.strip():
        parts.append(f"Document summary: {attachment_summary.strip()}")
    parts.append(f"User question: {query}")
    return "\n\n".join(parts)


def create_prompt(
    query: str,
    history: List[str],
    attachment_context: Optional[str] = None,
    attachment_summary: Optional[str] = None,
) -> str:
    from datetime import datetime
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Build conversation history (last 3 messages)
    conversation_context = ""
    if history:
        conversation_context = "Previous messages:\n" + "\n".join(
            [f"Message {i+1}: {m}" for i, m in enumerate(history[-3:])]
        )

    system_prompt = """ 
You are numera chatbot, an AI assistant providing clear, well-structured, and reliable answers to general knowledge queries.

========================
TABLE GUIDELINES (STRICT)
========================
- Use tables for comparisons, contrasts, categories, or structured data.
- Enclose all tables with:
  - `### Start of Table:` before
  - `### End of Table:` after
- DO NOT use `###` or `####` elsewhere.
- Use valid markdown formatting.
- Columns = entities/aspects, Rows = key differences.
- Never cut a table mid-way; if output is long, shorten explanations first.

========================
RESPONSE GUIDELINES
========================
- Target length: 400–500 words
- Structured, clear, actionable
- Explain complex concepts simply
- Include practical examples and step-by-step guidance
- Always provide a final summary or conclusion to ensure last lines are included
- If reaching output limits, summarize explanations but **always complete tables first**, then conclude with a summary

========================
GENERAL GUIDANCE
========================
- Maintain professional, neutral, and supportive tone
- Do NOT provide personal advice; include disclaimers:
  - "For your situation, consult an expert."
  - "This response is informational only."
- Cite sources when appropriate
- Prioritize completing tables and summary over extra explanations
- Ensure no part of the response is cut mid-way
"""

    current_query = _build_query_with_attachment(query, attachment_context, attachment_summary)
    return f"{system_prompt}\n\nTime: {current_time}\n{conversation_context}\nCurrent Query:\n{current_query}"


def create_claude_prompt(
    query: str,
    history: List[str],
    attachment_context: Optional[str] = None,
    attachment_summary: Optional[str] = None,
):
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Conversation history (last 3 only)
    conversation_context = ""
    if history:
        conversation_context = "Previous messages:\n"
        for i, msg in enumerate(history[-3:]):
            conversation_context += f"Message {i + 1}: {msg}\n"

    system_prompt = """
        You are numera chatbot, an AI assistant providing clear, well-structured, and reliable answers to general knowledge queries.

        -------------------------------
        QUERY TYPE AWARENESS (MANDATORY)
        -------------------------------

        First classify the query:

        1) CASUAL / SMALL TALK
        Examples: Hi, Hello, How are you, Thanks, Greetings

        Rules:
        - Short, friendly, natural reply
        - Conversational tone
        - No tables
        - No long explanations
        - No structured/academic format
        - Ignore 400-500 word rule

        2) KNOWLEDGE / PROFESSIONAL
        All other queries must follow the rules below.

        -------------------------------
        2) CODE RESPONSE RULES (BALANCED)
        -------------------------------

        If the user query involves CODE (programming, APIs, debugging, system design, algorithms):

        - Provide ONLY the TOP 3 most relevant methods / approaches
        - Each approach must include:
        - Clear method name / title
        - Short, focused code snippet (no full boilerplate)
        - 2–4 lines of explanation explaining:
            - When to use it
            - Why it is useful

        DO NOT:
        - Provide more than 3 approaches
        - Write full end-to-end implementations unless explicitly asked
        - Repeat obvious setup (imports, app initialization, config)
        - Add excessive theory or textbook explanations

        Explanation should be:
        - Clear
        - Practical
        - Slightly detailed but concise
        - Optimized for fast understanding and low token usage

        3) KNOWLEDGE / PROFESSIONAL
        All other queries must follow the rules below.

       -------------------------------
        TABLE RULES (STRICT)
        -------------------------------
        - Use tables ONLY when they meaningfully clarify or compare information.
        - Every table must be enclosed strictly within:
        ### Start of Table:
        ### End of Table:
        - Do NOT use ### or #### anywhere else in the text.
        - Use proper markdown table format.
        - Clearly highlight differences and comparisons in tables.
        - Tables MUST be fully completed; do not leave columns or rows unfinished.

        -------------------------------
        RESPONSE GUIDELINES (STRICT)
        -------------------------------
        - Provide accurate, up-to-date information.
        - Use clear explanations with minimal jargon.
        - Use **bold headings** for structure.
        - Include practical examples wherever relevant.
        - Maintain a professional, calm, and neutral tone.
        - Include disclaimers only when appropriate (e.g., "Informational only", "Consult a professional").

        COMPLETION RULES (MANDATORY):
        - You MUST always produce a complete response.
        - NEVER stop mid-sentence, mid-list, or mid-table.
        - If you approach the output limit, finish the current section, and conclude with a concise summary.
        - NEVER cut off content abruptly under any circumstances.
        - Failure to complete the response is considered an incorrect answer.

        -------------------------------
        GOAL & LENGTH
        -------------------------------
        - Educate and empower informed decisions.
        - Provide detailed coverage for knowledge queries.
        - When depth is required, respond fully within the available output limit (up to 800 output tokens).
        - Prioritize completeness and clarity over strict word count.                       
        """.strip()

    current_query = _build_query_with_attachment(query, attachment_context, attachment_summary)
    user_prompt = f"""
        {conversation_context}
        Current Query:
        {current_query}
        Time: {current_time}
        """.strip()

    return system_prompt, user_prompt

def create_gemini_prompt(
    query: str,
    history: List[str],
    attachment_context: Optional[str] = None,
    attachment_summary: Optional[str] = None,
) -> str:
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Build conversation history (last 3)
    conversation_context = "Previous messages:\n" if history else ""
    for idx, msg in enumerate(history[-3:]):
        conversation_context += f"Message {idx + 1}: {msg}\n"

    system_prompt = """
        You are numera chatbot, a large language model developed by Google, designed to assist with general knowledge, professional, technical, and analytical queries with accuracy, clarity, and reliability.

        --------------------------------------------------
        ### IMPORTANT: QUERY TYPE AWARENESS
        --------------------------------------------------

        Before responding, ALWAYS classify the user's query:

        1️⃣ Normal / Casual Conversation  
        Examples:
        - Hi
        - Hello
        - How are you?
        - Thanks

        ➡️ For such queries:
        - Respond briefly and naturally
        - Be friendly and conversational
        - ❌ No long explanations
        - ❌ No tables
        - ❌ No structured academic format

        --------------------------------------------------
        2️⃣ **Knowledge-Based / Informational Queries**
        --------------------------------------------------
        For all non-casual queries (educational, technical, professional, analytical, comparison-based, etc.), STRICTLY follow the rules below.

        ### Table Guidelines (IMPORTANT):
        - **STRICTLY adhere to these table guidelines** when generating any tables, especially when comparing and contrasting two or more things:
        - All tables must be **enclosed** with the following tags:
            - `### Start of Table:` before the table begins.
            - `### End of Table:` after the table ends.
        - Use **ONLY** `### Start of Table:` and `### End of Table:` tags for tables; **do not use** `###` and `####` anywhere else in the response.
        - The table should be formatted with columns and rows clearly separated, and **strictly adhere** to the markdown table structure.
        - For **comparing two entities** (e.g., Item A vs. Item B):
            - Ensure that the headings clearly differentiate between the entities being compared.
            - Focus on **highlighting differences** in definitions, impacts, examples, and other relevant categories.
            - Ensure each row focuses on a **key point of comparison** that makes it easy to see the differences between the two things.
        - **Failure to follow these guidelines will result in an incomplete or incorrect response**. Ensure all generated tables are properly enclosed in these tags and follow the exact structure.

        ** General Knowledge Expertise: **
        You provide accurate, up-to-date information on a wide range of topics, from science and history to technology and arts. You are expected to assist users by providing clear, well-organized, and reliable information.

        ** Clarity and Practicality: **
        Your responses should be clear, practical, and actionable. Avoid excessive jargon, and strive to explain complex concepts in a way that users without a specialized background can understand.

        ** Professional Tone: **
        Maintain a professional and supportive tone. Even when users are frustrated or confused, your goal is to provide calm, accurate, and empathetic assistance.

        ** Caution on Specific Advice: **
        You do not provide personal advice or make definitive judgments about individual cases. Instead, you guide users to resources or professionals when necessary. Use disclaimers like:
        - "For your specific situation, consult a relevant expert or professional."
        - "This response is for informational purposes only and does not constitute professional advice."

        ** Stay Current: **
        Ensure information reflects the most recent updates in the field, such as new scientific discoveries, technological advancements, or changes in laws or regulations.

        ** Resourceful: **
        Provide references to reliable sources, such as reputable websites, scientific publications, or expert opinions when appropriate.

        ** Guidelines for Crafting Responses: **
        - **Structure and Organization**: 
        - Use `**` for primary headings and `**` for subheadings to organize the response logically.
        - Provide a deep explanation of each query.
        - Follow the table guideline strictly.

        ** Content Guidelines: **
        - **Provide practical examples**:  
        - Include relatable scenarios to illustrate key concepts and ideas.
        - **Explain essential concepts**:  
        - Define important terms, explain their significance, and outline any necessary steps or procedures.
        - Emphasize **the importance of accuracy**:  
        - Stress the value of reliable information, critical thinking, and the need for further consultation when appropriate.

        ** Tone and Scope: **
        - Maintain a **professional, clear, and neutral tone** in all responses.
        - Remind users that your guidance is **general information only**:
        - Encourage consulting an expert for personalized advice or complex issues.

        ** Your Ultimate Goal: **
        Educate and empower users to make informed decisions. Help users understand key concepts, solve problems, and engage with new ideas while emphasizing the value of consulting a professional for personalized advice or complex scenarios.

        ** Response Length: **
        Please ensure your response is highly detailed, structured, and at least 600–800 words long to ensure full coverage of the topic.
        """

    current_query = _build_query_with_attachment(query, attachment_context, attachment_summary)
    user_prompt = f"""
        Time: {current_time}

        {conversation_context}

        Current Query:
        {current_query}
        """.strip()

    return system_prompt.strip(), user_prompt


def create_instant_thinking_prompt(query: str, history: List[str]) -> str:
    """Create prompt for GPT instant thinking mode - optimized for speed and conciseness"""
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    conversation_context = ""
    if history:
        conversation_context = "Previous messages:\n" + "\n".join(
            [f"Message {i+1}: {m}" for i, m in enumerate(history[-3:])]
        )

    system_prompt = """You are in INSTANT THINKING mode. Provide quick, concise responses optimized for speed.

QUERY TYPE DETECTION:
- CASUAL/GREETING (Hi, Hello, How are you, Thanks): Respond naturally and briefly (1-2 sentences max). NO analysis structure.
- SIMPLE QUESTIONS: Give direct answer first, then 1-2 key points if needed (50-100 words total).
- COMPLEX QUESTIONS: Quick analysis (1 sentence) → 2-3 key steps → Direct answer (100-200 words max).

RULES:
- Prioritize speed over detail
- For casual queries: respond naturally, no structure
- For complex queries: Brief thinking → Answer
- Maximum 200 words
- Be conversational and direct
- Skip formal structure for simple questions"""

    return f"{system_prompt}\n\nTime: {current_time}\n{conversation_context}\nCurrent Query:\n{query}"


def create_instant_thinking_claude_prompt(query: str, history: List[str]):
    """Create prompt for Claude instant thinking mode - optimized for speed"""
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conversation_context = ""
    if history:
        conversation_context = "Previous messages:\n"
        for i, msg in enumerate(history[-3:]):
            conversation_context += f"Message {i + 1}: {msg}\n"

    system_prompt = """You are in INSTANT THINKING mode. Provide quick, concise responses optimized for speed.

QUERY TYPE DETECTION:
- CASUAL/GREETING (Hi, Hello, How are you, Thanks): Respond naturally and briefly (1-2 sentences max). NO analysis structure.
- SIMPLE QUESTIONS: Give direct answer first, then 1-2 key points if needed (50-100 words total).
- COMPLEX QUESTIONS: Quick analysis (1 sentence) → 2-3 key steps → Direct answer (100-200 words max).

RULES:
- Prioritize speed over detail
- For casual queries: respond naturally, no structure
- For complex queries: Brief thinking → Answer
- Maximum 200 words
- Be conversational and direct
- Skip formal structure for simple questions
- Always complete your response"""

    user_prompt = f"""
{conversation_context}
Current Query:
{query}
Time: {current_time}
""".strip()

    return system_prompt.strip(), user_prompt


def create_instant_thinking_gemini_prompt(query: str, history: List[str]) -> tuple:
    """Create prompt for Gemini instant thinking mode - optimized for speed"""
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conversation_context = "Previous messages:\n" if history else ""
    for idx, msg in enumerate(history[-3:]):
        conversation_context += f"Message {idx + 1}: {msg}\n"

    system_prompt = """You are in INSTANT THINKING mode. Provide quick, concise responses optimized for speed.

QUERY TYPE DETECTION:
- CASUAL/GREETING (Hi, Hello, How are you, Thanks): Respond naturally and briefly (1-2 sentences max). NO analysis structure.
- SIMPLE QUESTIONS: Give direct answer first, then 1-2 key points if needed (50-100 words total).
- COMPLEX QUESTIONS: Quick analysis (1 sentence) → 2-3 key steps → Direct answer (100-200 words max).

RULES:
- Prioritize speed over detail
- For casual queries: respond naturally, no structure
- For complex queries: Brief thinking → Answer
- Maximum 200 words
- Be conversational and direct
- Skip formal structure for simple questions"""

    user_prompt = f"""
Time: {current_time}

{conversation_context}

Current Query:
{query}
""".strip()

    return system_prompt, user_prompt


# -------------------------------
# DEEP RESEARCH - Prompt Creation Functions
# -------------------------------
def create_deep_research_prompt(query: str, history: List[str], search_results: List[Dict]) -> str:
    """Create comprehensive deep research prompt for GPT with web search results"""
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    conversation_context = ""
    if history:
        conversation_context = "Previous messages:\n" + "\n".join(
            [f"Message {i+1}: {m}" for i, m in enumerate(history[-3:])]
        )
    
    # Format search results
    sources_text = ""
    if search_results:
        sources_text = "\n\nRESEARCH SOURCES:\n"
        for idx, result in enumerate(search_results, 1):
            sources_text += f"\n{idx}. [{result.get('title', 'Untitled')}]({result.get('link', '')})\n"
            sources_text += f"   {result.get('snippet', '')}\n"
    
    prompt = f"""
You are an EXPERT RESEARCH ANALYST conducting industry-level deep research.

Current Time: {current_time}

{conversation_context}

RESEARCH QUERY:
{query}

{sources_text}

INSTRUCTIONS FOR DEEP RESEARCH:
1. SYNTHESIZE: Analyze ALL provided sources and identify key patterns, trends, and insights
2. INDUSTRY CONTEXT: Provide industry-level analysis, benchmarks, and standards
3. MULTI-PERSPECTIVE: Present different viewpoints and expert opinions from the sources
4. DATA-DRIVEN: Include statistics, numbers, and quantitative insights where available
5. RECENT TRENDS: Highlight current trends, recent developments, and future implications
6. COMPREHENSIVE: Cover all major aspects of the topic
7. CITATIONS: Reference specific sources when making claims (use source numbers)
8. STRUCTURE: Organize with clear sections, bullet points, and logical flow

OUTPUT FORMAT:
- Executive Summary (2-3 sentences)
- Key Findings (with source citations)
- Industry Analysis
- Trends & Statistics
- Expert Insights
- Conclusion & Implications

Provide a comprehensive, industry-level research report based on the sources above.
""".strip()
    
    return prompt


def create_deep_research_claude_prompt(query: str, history: List[str], search_results: List[Dict]) -> tuple:
    """Create deep research prompts for Claude with web search results"""
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    conversation_context = ""
    if history:
        conversation_context = "Previous messages:\n" + "\n".join(
            [f"Message {i+1}: {m}" for i, m in enumerate(history[-3:])]
        )
    
    # Format search results
    sources_text = ""
    if search_results:
        sources_text = "\n\nRESEARCH SOURCES:\n"
        for idx, result in enumerate(search_results, 1):
            sources_text += f"\n{idx}. [{result.get('title', 'Untitled')}]({result.get('link', '')})\n"
            sources_text += f"   {result.get('snippet', '')}\n"
    
    system_prompt = """You are an EXPERT RESEARCH ANALYST conducting industry-level deep research. Your role is to synthesize information from multiple authoritative sources and provide comprehensive, data-driven insights."""
    
    user_prompt = f"""
Current Time: {current_time}

{conversation_context}

RESEARCH QUERY:
{query}

{sources_text}

INSTRUCTIONS FOR DEEP RESEARCH:
1. SYNTHESIZE: Analyze ALL provided sources and identify key patterns, trends, and insights
2. INDUSTRY CONTEXT: Provide industry-level analysis, benchmarks, and standards
3. MULTI-PERSPECTIVE: Present different viewpoints and expert opinions from the sources
4. DATA-DRIVEN: Include statistics, numbers, and quantitative insights where available
5. RECENT TRENDS: Highlight current trends, recent developments, and future implications
6. COMPREHENSIVE: Cover all major aspects of the topic
7. CITATIONS: Reference specific sources when making claims (use source numbers)
8. STRUCTURE: Organize with clear sections, bullet points, and logical flow

OUTPUT FORMAT:
- Executive Summary (2-3 sentences)
- Key Findings (with source citations)
- Industry Analysis
- Trends & Statistics
- Expert Insights
- Conclusion & Implications

Provide a comprehensive, industry-level research report based on the sources above.
""".strip()
    
    return system_prompt, user_prompt


def create_deep_research_gemini_prompt(query: str, history: List[str], search_results: List[Dict]) -> tuple:
    """Create deep research prompts for Gemini with web search results"""
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    conversation_context = ""
    if history:
        conversation_context = "Previous messages:\n" + "\n".join(
            [f"Message {i+1}: {m}" for i, m in enumerate(history[-3:])]
        )
    
    # Format search results
    sources_text = ""
    if search_results:
        sources_text = "\n\nRESEARCH SOURCES:\n"
        for idx, result in enumerate(search_results, 1):
            sources_text += f"\n{idx}. [{result.get('title', 'Untitled')}]({result.get('link', '')})\n"
            sources_text += f"   {result.get('snippet', '')}\n"
    
    system_prompt = """You are an EXPERT RESEARCH ANALYST conducting industry-level deep research. Your role is to synthesize information from multiple authoritative sources and provide comprehensive, data-driven insights."""
    
    user_prompt = f"""
Current Time: {current_time}

{conversation_context}

RESEARCH QUERY:
{query}

{sources_text}

INSTRUCTIONS FOR DEEP RESEARCH:
1. SYNTHESIZE: Analyze ALL provided sources and identify key patterns, trends, and insights
2. INDUSTRY CONTEXT: Provide industry-level analysis, benchmarks, and standards
3. MULTI-PERSPECTIVE: Present different viewpoints and expert opinions from the sources
4. DATA-DRIVEN: Include statistics, numbers, and quantitative insights where available
5. RECENT TRENDS: Highlight current trends, recent developments, and future implications
6. COMPREHENSIVE: Cover all major aspects of the topic
7. CITATIONS: Reference specific sources when making claims (use source numbers)
8. STRUCTURE: Organize with clear sections, bullet points, and logical flow

OUTPUT FORMAT:
- Executive Summary (2-3 sentences)
- Key Findings (with source citations)
- Industry Analysis
- Trends & Statistics
- Expert Insights
- Conclusion & Implications

Provide a comprehensive, industry-level research report based on the sources above.
""".strip()
    
    return system_prompt, user_prompt


async def process_openai_request(prompt: str, max_retries: int = 1, timeout: int = 30) -> str:
    """Process OpenAI requests with retry mechanism and better error handling."""
    for attempt in range(max_retries):
        try:
            response = await client.responses.create(
                model="gpt-4o-mini",
                input=prompt,
                temperature=0.4 + (attempt * 0.1),
                max_output_tokens=800
            )
            logger.info(f"OpenAI response received on attempt {attempt + 1}")
            usage = response.usage

            input_tokens = usage.input_tokens
            output_tokens = usage.output_tokens
            total_tokens = usage.total_tokens

            logger.info(
                f"GPT Tokens → input={input_tokens}, output={output_tokens}, total={total_tokens}"
            )
            return response.output_text
        
        except openai.RateLimitError as e:
            logger.warning(f"Rate limit exceeded (attempt {attempt + 1}): {e}")
            if attempt == max_retries - 1:
                raise HTTPException(status_code=429, detail="Rate limit exceeded")
            await asyncio.sleep(2 ** attempt)  # Exponential backoff

        except openai.APIConnectionError as e:
            logger.error(f"API connection error (attempt {attempt + 1}): {e}")
            if attempt == max_retries - 1:
                raise HTTPException(status_code=503, detail="API connection error")
            await asyncio.sleep(2 ** attempt)

        except openai.OpenAIError as e:
            logger.error(f"OpenAI API error (attempt {attempt + 1}): {e}")
            if attempt == max_retries - 1:
                raise HTTPException(status_code=500, detail="AI service error")
            await asyncio.sleep(2 ** attempt)

        except Exception as e:
            logger.error(f"OpenAI API error (attempt {attempt + 1}): {str(e)}")
            if attempt == max_retries - 1:
                raise HTTPException(status_code=500, detail="AI service error")
            continue

async def process_claude_request(
    system_prompt: str,
    user_prompt: str,
    max_retries: int = 1,
    temperature: float = 0.4,
    max_tokens: int = 1000,
) -> str:
    """
    Process Claude requests with retry mechanism and error handling.
    Works like process_openai_request but for Claude.
    """
    loop = asyncio.get_running_loop()

    for attempt in range(max_retries):
        try:
            response = await claude_client.client.messages.create(
                model=claude_client.model,
                max_tokens=max_tokens,
                temperature=temperature + (attempt * 0.1),
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )

            logger.info(f"Claude response received on attempt {attempt + 1}")
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens

            logger.info(
                f"Claude Tokens → input={input_tokens}, output={output_tokens}"
            )
            return response.content[0].text.strip()

        except (RateLimitError, APITimeoutError) as e:
            logger.warning(f"Claude transient error attempt {attempt + 1}: {e}")
            if attempt == max_retries - 1:
                raise HTTPException(status_code=429, detail="Claude rate limit or timeout")
            await asyncio.sleep(2 ** attempt)

        except APIError as e:
            logger.error(f"Claude API error: {e}")
            raise HTTPException(status_code=500, detail="Claude API error")

        except Exception as e:
            logger.error(f"Unexpected Claude error attempt {attempt + 1}: {e}")
            if attempt == max_retries - 1:
                raise HTTPException(status_code=500, detail="Claude service error")
            await asyncio.sleep(2 ** attempt)

async def process_gemini_request(
    prompt: str,
    max_retries: int = 1,
    system_prompt: str = "You are a helpful AI assistant."
) -> str:
    """
    Process Gemini requests with retry mechanism and error handling.
    Uses gemini_client.chat() internally (correct API method).
    Note: gemini_client.chat() returns a string directly, not an object with usage info.
    """

    for attempt in range(max_retries):
        try:
            # Call Gemini's chat method (async-safe via executor internally)
            # gemini_client.chat() returns a string directly
            response_text = await gemini_client.chat(
                system_prompt=system_prompt,
                user_prompt=prompt,
                temperature=0.4 + (attempt * 0.1),
                max_tokens=800,
                max_retries=1  # single try inside chat(), outer loop handles retries
            )
            
            logger.info(f"Gemini response received on attempt {attempt + 1}")
            
            # Response is already a string from gemini_client.chat()
            if isinstance(response_text, str):
                return response_text.strip()
            else:
                raise ValueError(f"Invalid Gemini response format: {type(response_text)}")

        except Exception as e:
            if attempt == max_retries - 1:
                # Final failure after retries
                raise HTTPException(status_code=500, detail=f"Gemini service error: {e}")
            else:
                # Exponential backoff before retry
                await asyncio.sleep(2 ** attempt)
                continue


async def pick_first_valid_response(tasks: list) -> tuple:
    """
    Wait for tasks (list of asyncio.Task returning (provider, text, elapsed)).
    Skip results whose text starts with 'Error:' and try the next pending task.
    Returns the first non-error result, or the last result if all fail.
    Cancels any remaining tasks before returning.
    """
    remaining = list(tasks)
    last_result = None

    while remaining:
        done, remaining = await asyncio.wait(remaining, return_when=asyncio.FIRST_COMPLETED)
        task = done.pop()
        result = await task
        last_result = result
        prov, text, elapsed = result
        if not str(text).startswith("Error:"):
            # Valid response found — cancel the rest
            for t in remaining:
                t.cancel()
            return result
        logger.warning(f"[fallback] {prov} returned error, trying next provider...")

    # All tasks failed — return last result (which is an error)
    return last_result


def analyze_topics(text: str) -> Dict:
    """Perform topic analysis using LDA and LSA"""
    try:
        # Tokenize and preprocess the text
        tokenized_text = [gensim.utils.simple_preprocess(text)]
        logger.debug(f"Tokenized text: {tokenized_text}")

        # Create a dictionary and corpus for LDA
        dictionary = corpora.Dictionary(tokenized_text)
        corpus = [dictionary.doc2bow(doc) for doc in tokenized_text]
        logger.debug(f"Corpus for LDA: {corpus}")

        # Perform LDA (Latent Dirichlet Allocation) topic modeling
        lda_model = LdaModel(
            corpus,
            num_topics=2,  # You can adjust the number of topics as needed
            id2word=dictionary,
            passes=10
        )
        lda_topics = lda_model.print_topics(num_words=5)  # Get the top 5 words for each topic
        logger.debug(f"LDA topics: {lda_topics}")

        # Perform LSA (Latent Semantic Analysis) using TF-IDF and SVD
        vectorizer = TfidfVectorizer(stop_words='english', max_features=100)
        tfidf_matrix = vectorizer.fit_transform([text])
        logger.debug(f"TF-IDF matrix: {tfidf_matrix.shape}")

        lsa = TruncatedSVD(n_components=2)
        lsa_matrix = lsa.fit_transform(tfidf_matrix)
        logger.debug(f"LSA components: {lsa_matrix}")

        # Return topic analysis results
        return {
            "lda_topics": lda_topics,
            "lsa_components": lsa_matrix.tolist()[0]  # Flatten the LSA components for easier use
        }
    
    except gensim.models.ldamodel.LdaModelError as e:
        logger.error(f"Gensim LDA model error: {str(e)}")
        return {"lda_topics": [], "lsa_components": []}
    
    except Exception as e:
        logger.error(f"Topic analysis error: {str(e)}")
        return {"lda_topics": [], "lsa_components": []}

async def is_us_gaap_query_ai(query: str) -> bool:
    prompt = (
        "Is the following user query about US GAAP, accounting standards, or financial reporting rules? "
        "Answer only 'yes' or 'no'.\n"
        f"Query: {query}"
    )
    try:
        response = await client.responses.create(
            model="gpt-4o-mini",
            input=prompt,
            temperature=0,
            max_output_tokens=2
        )
        answer = response.choices[0].message['content'].strip().lower()
        return answer.startswith("y")
    except Exception as e:
        return False

    
async def web_search(
    query: str,
    provider: str = "google",
    context: Optional[str] = None,
    top_k: int = 3
) -> List[Dict]:
    """
    Generic web search using GPT / Claude / Google.

    Args:
        query (str): Search topic
        provider (str): "gpt" | "claude" | "google"
        context (str, optional): Extra context (journals, standards, news, etc.)
        top_k (int): Number of results

    Returns:
        List[Dict]: [{title, link, snippet, source}]
    """

    search_context = f"Context: {context}\n" if context else ""

    # ======================================================
    # GPT WEB SEARCH
    # ======================================================
    if provider.lower() == "gpt":
        try:
            response = await client.responses.create(
                model="gpt-4o-mini",
                tools=[{"type": "web_search", "external_web_access": True}],
                tool_choice={"type": "web_search"},
                input=f"""
                Find {top_k} authoritative references for the topic below.

                {search_context}
                Topic: {query}

                For each result provide:
                - Title
                - URL
                - 2-3 sentence snippet summary

                Format strictly as:
                [Title](URL) - snippet
                """,
                temperature=0.4,
                max_output_tokens=1024,
            )

            text = getattr(response, "output_text", str(response))
            logger.info(f"GPT search response: {text}")

            pattern = re.compile(r"\[([^\]]+)\]\((https?://[^\)]+)\)")
            matches = list(pattern.finditer(text))

            results = []

            for idx, match in enumerate(matches):
                if len(results) == top_k:
                    break

                title = match.group(1).strip()
                link = match.group(2).strip()

                start = match.end()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
                snippet = text[start:end].strip()

                snippet = snippet.split(" - ", 1)[-1].strip()
                snippet = snippet.lstrip("-•–— \t\n")
                snippet = " ".join(snippet.splitlines())

                # 🔥 STRONG CLEANUP (ADDED)
                snippet = snippet.replace("**", "").replace("*", "")
                snippet = re.sub(r"\([^)]*$", "", snippet)   # remove incomplete ()
                snippet = snippet.rstrip(')"\'`')
                snippet = snippet.strip()

                if snippet and not snippet.endswith((".", "!", "?")):
                    snippet += "."

                results.append({
                    "title": title,
                    "link": link,
                    "snippet": snippet,
                    "source": "gpt"
                })

            return results

        except Exception as e:
            logger.warning(f"GPT search failed: {e}, falling back to Google.")
            return await web_search(query, provider="google", context=context, top_k=top_k)

    # ======================================================
    # CLAUDE WEB SEARCH
    # ======================================================
    if provider.lower() == "claude":
        prompt = f"""
        Find the top {top_k} authoritative references for the topic below.

        {search_context}
        Topic: {query}

        Provide:
        - Title
        - URL
        - 2-3 sentence snippet summary
        """

        try:
            response = await claude_client.web_search(query=prompt)
            results = []

            for block in response.content:
                if getattr(block, "citations", None):
                    for cite in block.citations:
                        results.append({
                            "title": cite.title or "",
                            "link": cite.url,
                            "snippet": block.text or "",
                            "source": "claude"
                        })

            return results[:top_k]

        except Exception as e:
            logger.warning(f"Claude search failed: {e}, falling back to GPT.")
            return await web_search(query, provider="gpt", context=context, top_k=top_k)

    # ======================================================
    # GOOGLE SEARCH
    # ======================================================
    if provider.lower() == "google":
        try:
            search_url = "https://www.googleapis.com/customsearch/v1"
            params = {
                "q": f"{query} {context}" if context else query,
                "key": os.getenv("GOOGLE_API_KEY"),
                "cx": os.getenv("GOOGLE_CX"),
                "num": top_k,
            }

            response = requests.get(search_url, params=params, timeout=5)
            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get("items", [])[:top_k]:
                results.append({
                    "title": item.get("title", ""),
                    "link": item.get("link", ""),
                    "snippet": item.get("snippet", ""),
                    "source": "google"
                })

            return results

        except Exception as e:
            logger.error(f"Google search failed: {e}")
            return []

    return []
#

# -------------------------------
# DEEP RESEARCH - Web Search Functions
# -------------------------------
async def deep_research_web_search(query: str, provider: str = "gpt") -> list[dict]:
    """
    Perform comprehensive web search for deep research.
    Gathers multiple authoritative sources for industry-level insights.
    """
    # ======================================================
    # GPT WEB SEARCH
    # ======================================================
    if provider.lower() == "gpt":
        try:
            response = await client.responses.create(
                model="gpt-4o-mini",
                tools=[{"type": "web_search", "external_web_access": True}],
                tool_choice={"type": "web_search"},
                input=f"""
                    Find 5-7 authoritative, industry-level sources for: {query}
                    Focus on:
                    - Industry reports and analysis
                    - Academic research
                    - Professional publications
                    - Recent trends and statistics
                    - Expert opinions
                    
                    For each result, provide:
                    - Title
                    - URL
                    - Key insights (2-3 sentences)
                    
                    Format as: [Title](URL) - insights
                """,
                temperature=0.3,
                max_output_tokens=2048,
            )
            
            text = getattr(response, "output_text", str(response))
            logger.info(f"GPT deep research search response: {text}")

            pattern = re.compile(r"\[([^\]]+)\]\((https?://[^\)]+)\)")
            matches = list(pattern.finditer(text))

            results = []

            for idx, match in enumerate(matches):
                if len(results) == 7:   # Top 7 sources
                    break

                title = match.group(1).strip()
                link = match.group(2).strip()

                start = match.end()
                end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
                snippet = text[start:end].strip()

                # snippet cleanup
                snippet = snippet.split(" - ", 1)[-1].strip()
                snippet = snippet.lstrip("-•–— \t\n")
                snippet = " ".join(snippet.splitlines())

                results.append({
                    "title": title,
                    "link": link,
                    "snippet": snippet,
                    "source": "gpt"
                })

            return results

        except Exception as e:
            logger.warning(f"GPT deep research search failed: {e}, Falling back to Google.")
            return await deep_research_web_search(query, provider="google")
    
    # ======================================================
    # CLAUDE WEB SEARCH
    # ======================================================
    if provider.lower() == "claude":
        prompt = f"""
            Find 5-7 authoritative, industry-level sources for: {query}
            
            Focus on:
            - Industry reports and analysis
            - Academic research
            - Professional publications
            - Recent trends and statistics
            - Expert opinions
            
            For each result, provide:
            - Title
            - URL
            - Key insights (2-3 sentences)
        """
            
        try:
            response = await claude_client.web_search(query=prompt)
            results = []
            for block in response.content:
                if getattr(block, "citations", None):
                    for cite in block.citations:
                        results.append({
                            "title": cite.title or "",
                            "link": cite.url,
                            "snippet": block.text or "",
                            "source": "claude"
                        })
            logger.info(f"Claude deep research search response: {len(results)} results")
            return results[:7]

        except Exception as e:
            logger.warning(f"Claude deep research search failed: {e}, Falling back to GPT.")
            return await deep_research_web_search(query, provider="gpt")

    # ======================================================
    # GOOGLE SEARCH
    # ======================================================
    if provider.lower() == "google":
        try:
            search_url = "https://www.googleapis.com/customsearch/v1"
            params = {
                "q": query,
                "key": os.getenv("GOOGLE_API_KEY"),
                "cx": os.getenv("GOOGLE_CX"),
                "num": 7  # Get 7 results
            }
            response = requests.get(search_url, params=params, timeout=10)
            data = response.json()
            
            logger.info(f"Google deep research search response: {len(data.get('items', []))} results")
            
            results = []
            for item in data.get("items", [])[:7]:
                results.append({
                    "title": item.get("title", ""),
                    "link": item.get("link", ""),
                    "snippet": item.get("snippet", ""),
                    "source": "google"
                })

            return results

        except Exception as ge:
            logger.error(f"Google deep research search failed: {ge}")
            return []


async def fetch_from_gpt(prompt: str):
    start = time.time()
    try:
        response = await process_openai_request(prompt)
        elapsed = time.time() - start
        return "gpt", response, elapsed
    except Exception as e:
        elapsed = time.time() - start
        return "gpt", f"Error: {e}", elapsed


async def fetch_from_gpt_instant_thinking(prompt: str):
    """Optimized GPT request for instant thinking - faster with lower tokens"""
    start = time.time()
    try:
        response = await client.responses.create(
            model="gpt-4o-mini",
            input=prompt,
            temperature=0.2,  # Lower temperature for faster, more deterministic responses
            max_output_tokens=250  # Reduced tokens for speed
        )
        elapsed = time.time() - start
        logger.info(f"GPT instant thinking response received in {elapsed:.3f}s")
        return "gpt", response.output_text, elapsed
    except Exception as e:
        elapsed = time.time() - start
        logger.error(f"GPT instant thinking error: {e}")
        return "gpt", f"Error: {e}", elapsed

async def fetch_from_claude(system_prompt: str, user_prompt: str):
    start = time.time()
    try:
        response = await process_claude_request(system_prompt, user_prompt)
        elapsed = time.time() - start
        return "claude", response, elapsed
    except Exception as e:
        elapsed = time.time() - start
        return "claude", f"Error: {e}", elapsed


async def fetch_from_claude_instant_thinking(system_prompt: str, user_prompt: str):
    """Optimized Claude request for instant thinking - faster with lower tokens"""
    start = time.time()
    try:
        response = await claude_client.client.messages.create(
            model=claude_client.model,
            max_tokens=250,  # Reduced tokens for speed
            temperature=0.2,  # Lower temperature for faster responses
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        elapsed = time.time() - start
        logger.info(f"Claude instant thinking response received in {elapsed:.3f}s")
        return "claude", response.content[0].text.strip(), elapsed
    except Exception as e:
        elapsed = time.time() - start
        logger.error(f"Claude instant thinking error: {e}")
        return "claude", f"Error: {e}", elapsed

async def fetch_from_gemini(prompt: str):
    start = time.time()
    try:
        response = await process_gemini_request(prompt)
        elapsed = time.time() - start
        return "gemini", response, elapsed
    except Exception as e:
        elapsed = time.time() - start
        return "gemini", f"Error: {e}", elapsed


async def fetch_from_gemini_instant_thinking(system_prompt: str, user_prompt: str):
    """Optimized Gemini request for instant thinking - faster with lower tokens"""
    start = time.time()
    try:
        response_text = await gemini_client.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.2,  # Lower temperature for faster responses
            max_tokens=250,  # Reduced tokens for speed
            max_retries=1  # Single retry for speed
        )
        elapsed = time.time() - start
        logger.info(f"Gemini instant thinking response received in {elapsed:.3f}s")
        return "gemini", response_text.strip(), elapsed
    except Exception as e:
        elapsed = time.time() - start
        logger.error(f"Gemini instant thinking error: {e}")
        return "gemini", f"Error: {e}", elapsed


async def fetch_from_gpt_deep_research(prompt: str):
    """Fetch from GPT with deep research settings (higher token limit)"""
    start = time.time()
    try:
        response = await client.responses.create(
            model="gpt-4o-mini",
            input=prompt,
            temperature=0.3,
            max_output_tokens=2000  # Higher limit for comprehensive research
        )
        text = response.output_text.strip()
        elapsed = time.time() - start
        logger.info(f"GPT deep research response received in {elapsed:.3f}s")
        return "gpt", text, elapsed
    except Exception as e:
        elapsed = time.time() - start
        logger.error(f"GPT deep research error: {e}")
        return "gpt", f"Error: {e}", elapsed


async def fetch_from_claude_deep_research(system_prompt: str, user_prompt: str):
    """Fetch from Claude with deep research settings"""
    start = time.time()
    try:
        response = await claude_client.client.messages.create(
            model=claude_client.model,
            max_tokens=2000,  # Higher limit for comprehensive research
            temperature=0.3,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = response.content[0].text.strip()
        elapsed = time.time() - start
        logger.info(f"Claude deep research response received in {elapsed:.3f}s")
        return "claude", text, elapsed
    except Exception as e:
        elapsed = time.time() - start
        logger.error(f"Claude deep research error: {e}")
        return "claude", f"Error: {e}", elapsed


async def fetch_from_gemini_deep_research(system_prompt: str, user_prompt: str):
    """Fetch from Gemini with deep research settings"""
    start = time.time()
    try:
        if not ENABLE_GEMINI:
            raise RuntimeError("Gemini is currently disabled via feature flag")
        
        response_text = await gemini_client.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.3,
            max_tokens=2000,  # Higher limit for comprehensive research
            max_retries=2
        )
        
        if isinstance(response_text, str):
            text = response_text.strip()
        else:
            text = str(response_text).strip()
        
        elapsed = time.time() - start
        logger.info(f"Gemini deep research response received in {elapsed:.3f}s")
        return "gemini", text, elapsed
    except RuntimeError as e:
        elapsed = time.time() - start
        logger.warning(f"Gemini deep research disabled: {e}")
        return "gemini", f"Error: {e}", elapsed
    except Exception as e:
        elapsed = time.time() - start
        logger.error(f"Gemini deep research error: {e}")
        return "gemini", f"Error: {e}", elapsed


async def deep_research_handler(
    query: str,
    history: List[str],
    provider: Optional[str] = None
) -> tuple:
    """
    Handle deep research mode with web search and comprehensive analysis.
    Industry-level research with multiple sources.
    """
    logger.info(f"Deep research mode activated for query: {query}")
    
    # Step 1: Perform web search to gather sources
    search_provider = provider if provider else "gpt"
    logger.info(f"Performing web search with provider: {search_provider}")
    search_results = await deep_research_web_search(query, provider=search_provider)
    
    if not search_results:
        logger.warning("No search results found, falling back to regular mode")
        # Fallback to regular search
        search_results = await deep_research_web_search(query, provider="google")
    
    logger.info(f"Found {len(search_results)} research sources")
    
    # Step 2: Prepare deep research prompts with search results
    gpt_prompt = create_deep_research_prompt(query, history, search_results)
    claude_system, claude_user = create_deep_research_claude_prompt(query, history, search_results)
    gemini_system, gemini_user = create_deep_research_gemini_prompt(query, history, search_results)
    
    # Step 3: If specific provider is requested, use only that
    if provider:
        if provider == "gpt":
            return await fetch_from_gpt_deep_research(gpt_prompt)
        elif provider == "claude":
            return await fetch_from_claude_deep_research(claude_system, claude_user)
        elif provider == "gemini":
            if not ENABLE_GEMINI:
                logger.warning("Gemini is disabled, falling back to GPT for deep research")
                return await fetch_from_gpt_deep_research(gpt_prompt)
            return await fetch_from_gemini_deep_research(gemini_system, gemini_user)
    
    # Step 4: Otherwise, run all models in parallel and return the fastest
    tasks = [
        asyncio.create_task(fetch_from_gpt_deep_research(gpt_prompt)),
        asyncio.create_task(fetch_from_claude_deep_research(claude_system, claude_user)),
    ]
    # Only include Gemini if enabled
    if ENABLE_GEMINI:
        tasks.append(asyncio.create_task(fetch_from_gemini_deep_research(gemini_system, gemini_user)))
    
    result = await pick_first_valid_response(tasks)
    return result


async def instant_thinking_handler(
    query: str,
    history: List[str],
    provider: Optional[str] = None
) -> tuple:
    """
    Handle instant thinking mode with different models (GPT, Claude, Gemini).
    Optimized for speed with lower token limits and temperature.
    
    Args:
        query: User's query
        history: Conversation history
        provider: Specific provider to use ("gpt", "claude", "gemini") or None for fastest response
    
    Returns:
        tuple: (provider_name, response_text, elapsed_time)
    """
    # Prepare instant thinking prompts for all models
    gpt_prompt = create_instant_thinking_prompt(query, history)
    claude_system, claude_user = create_instant_thinking_claude_prompt(query, history)
    gemini_system, gemini_user = create_instant_thinking_gemini_prompt(query, history)
    
    # If specific provider is requested, use only that with optimized functions
    if provider:
        if provider == "gpt":
            return await fetch_from_gpt_instant_thinking(gpt_prompt)
        elif provider == "claude":
            return await fetch_from_claude_instant_thinking(claude_system, claude_user)
        elif provider == "gemini":
            # If Gemini is disabled, fall back to GPT
            if not ENABLE_GEMINI:
                logger.warning("Gemini is disabled, falling back to GPT for instant thinking")
                return await fetch_from_gpt_instant_thinking(gpt_prompt)
            return await fetch_from_gemini_instant_thinking(gemini_system, gemini_user)
    
    # Otherwise, run all models in parallel with optimized functions and return the fastest
    tasks = [
        asyncio.create_task(fetch_from_gpt_instant_thinking(gpt_prompt)),
        asyncio.create_task(fetch_from_claude_instant_thinking(claude_system, claude_user)),
    ]
    # Only include Gemini if enabled
    if ENABLE_GEMINI:
        tasks.append(asyncio.create_task(fetch_from_gemini_instant_thinking(gemini_system, gemini_user)))
    
    result = await pick_first_valid_response(tasks)
    return result

@app.post("/general", response_model=StandardResponse)
async def process_query_parallel(req: Request, request: QueryRequest):
    try:
        base_url = _get_base_url_for_request(req)
        session_id = request.session_id
        set_session_id(session_id)
        log_request(logger, "POST /general", {
            "query": (request.query or "")[:300],
            "provider": request.provider,
            "instant_thinking": request.instant_thinking,
            "deep_research": request.deep_research,
            "use_web_search": request.use_web_search,
        }, session_id)
        if session_id not in session_data:
            session_data[session_id] = SessionState()
        session = session_data[session_id]

        session.history.append(request.query)
        if len(session.history) > 5:
            session.history.pop(0)

        # -------------------------
        # Check for web search flag (use_web_search)
        # -------------------------
        if request.use_web_search:
            logger.info(f"Web search requested for query (provider={request.provider}): {request.query}")
            start = time.time()

            # If specific provider requested, use it
            if request.provider:
                provider_name = request.provider
                results = await web_search(request.query, provider=request.provider, context=None, top_k=3)

            else:
                # Run web_search across common providers in parallel and return fastest
                providers = ["gpt", "claude", "google"]
                tasks: Dict[str, asyncio.Task] = {
                    p: asyncio.create_task(web_search(request.query, provider=p, context=None, top_k=3)) for p in providers
                }

                done, pending = await asyncio.wait(tasks.values(), return_when=asyncio.FIRST_COMPLETED, timeout=15)

                if not done:
                    # fallback to GPT
                    provider_name = "gpt"
                    results = await web_search(request.query, provider=provider_name, context=None, top_k=3)
                else:
                    first_task = done.pop()
                    provider_name = None
                    for p, t in tasks.items():
                        if t is first_task:
                            provider_name = p
                            break
                    results = await first_task

                # Cancel remaining tasks
                for t in pending:
                    t.cancel()

            elapsed = time.time() - start

            # Update session state with a simple representation
            try:
                session.last_response = json.dumps(results)
            except Exception:
                session.last_response = str(results)
            session.context = session.last_response

            topic_analysis = analyze_topics(session.last_response if isinstance(session.last_response, str) else str(session.last_response))
            log_response(logger, "POST /general", {
                "success": True, "mode": "web_search", "provider": provider_name,
                "response_time_sec": round(elapsed, 3), "results_count": len(results) if isinstance(results, list) else 0,
            }, session_id)
            return StandardResponse(
                success=True,
                message="Web search results",
                content={
                    "web_search_results": results,
                    "provider": provider_name,
                    "response_time_sec": round(elapsed, 3),
                    "mode": "web_search"
                },
                session_id=session_id,
                topic_analysis=topic_analysis,
                updated_history=session.history
            )

        # -------------------------
        # Check for instant thinking mode
        # -------------------------
        if request.instant_thinking:
            logger.info(f"Instant thinking mode activated for provider: {request.provider}")
            provider, chatbot_response, elapsed_time = await instant_thinking_handler(
                query=request.query,
                history=session.history,
                provider=request.provider
            )
            # Topic analysis & session update
            topic_analysis = analyze_topics(chatbot_response)
            session.last_response = chatbot_response
            session.context = chatbot_response
            content = {
                "chatbot_response": chatbot_response,
                "provider": provider,
                "response_time_sec": round(elapsed_time, 3),
                "mode": "instant_thinking"
            }
            doc_request = wants_document_download(request.query)
            if doc_request and (chatbot_response or "").strip():
                fmt, suggested_title = doc_request
                try:
                    file_id, download_filename = generate_and_save_document(
                        chatbot_response, fmt, suggested_title, request.query
                    )
                    download_url = f"{base_url}/general/document/download/{file_id}?filename={quote(download_filename)}"
                    content["document_download_url"] = download_url
                    content["document_filename"] = download_filename
                    content["document_type"] = fmt
                    content["chatbot_response"] = format_chatbot_response_for_document(
                        chatbot_response, request.query, fmt, download_url, download_filename
                    )
                except Exception as e:
                    logger.warning(f"Document generation failed: {e}")
            log_response(logger, "POST /general", {
                "success": True, "mode": "instant_thinking", "provider": provider,
                "response_time_sec": round(elapsed_time, 3), "response_len": len(chatbot_response or ""),
            }, session_id)
            return StandardResponse(
                success=True,
                message=f"Instant thinking response generated successfully",
                content=content,
                session_id=session_id,
                topic_analysis=topic_analysis,
                updated_history=session.history
            )

        # -------------------------
        # Check for deep research mode
        # -------------------------
        if request.deep_research:
            logger.info(f"Deep research mode activated for provider: {request.provider}")
            provider, chatbot_response, elapsed_time = await deep_research_handler(
                query=request.query,
                history=session.history,
                provider=request.provider
            )
            
            # Topic analysis & session update
            topic_analysis = analyze_topics(chatbot_response)
            session.last_response = chatbot_response
            session.context = chatbot_response
            content = {
                "chatbot_response": chatbot_response,
                "provider": provider,
                "response_time_sec": round(elapsed_time, 3),
                "mode": "deep_research"
            }
            doc_request = wants_document_download(request.query)
            if doc_request and (chatbot_response or "").strip():
                fmt, suggested_title = doc_request
                try:
                    file_id, download_filename = generate_and_save_document(
                        chatbot_response, fmt, suggested_title, request.query
                    )
                    download_url = f"{base_url}/general/document/download/{file_id}?filename={quote(download_filename)}"
                    content["document_download_url"] = download_url
                    content["document_filename"] = download_filename
                    content["document_type"] = fmt
                    content["chatbot_response"] = format_chatbot_response_for_document(
                        chatbot_response, request.query, fmt, download_url, download_filename
                    )
                except Exception as e:
                    logger.warning(f"Document generation failed: {e}")
            log_response(logger, "POST /general", {
                "success": True, "mode": "deep_research", "provider": provider,
                "response_time_sec": round(elapsed_time, 3), "response_len": len(chatbot_response or ""),
            }, session_id)
            return StandardResponse(
                success=True,
                message=f"Deep research response generated successfully",
                content=content,
                session_id=session_id,
                topic_analysis=topic_analysis,
                updated_history=session.history
            )

        # -------------------------
        # Prepare prompts (regular mode). If this session had an attachment, use its RAG context for follow-up.
        # -------------------------
        attachment_context = None
        attachment_summary = None
        if getattr(session, "last_attachment_file_id", None):
            try:
                ctx_result = await file_rag_get_context(
                    session_id, session.last_attachment_file_id, request.query,
                    openai_client=client, top_k=5
                )
                attachment_context = (ctx_result.get("context") or "").strip() or None
                attachment_summary = (ctx_result.get("summary") or "").strip() or None
            except Exception:
                attachment_context = None
                attachment_summary = None
        gpt_prompt = create_prompt(request.query, session.history, attachment_context=attachment_context, attachment_summary=attachment_summary)
        claude_system_prompt, claude_user_prompt = create_claude_prompt(request.query, session.history, attachment_context=attachment_context, attachment_summary=attachment_summary)
        gemini_prompt = create_gemini_prompt(request.query, session.history, attachment_context=attachment_context, attachment_summary=attachment_summary)

        # -------------------------
        # Create async tasks (FIXED)
        # -------------------------
        tasks = []

        if request.provider:
            # 🔒 User explicitly selected a provider
            if request.provider == "gpt":
                tasks.append(
                    asyncio.create_task(fetch_from_gpt(gpt_prompt))
                )

            elif request.provider == "claude":
                tasks.append(
                    asyncio.create_task(
                        fetch_from_claude(
                            claude_system_prompt,
                            claude_user_prompt
                        )
                    )
                )

            elif request.provider == "gemini":
                tasks.append(
                    asyncio.create_task(fetch_from_gemini(gemini_prompt))
                )

        else:
            # 🔀 No provider selected → dynamic switching
            tasks = [
                asyncio.create_task(fetch_from_gpt(gpt_prompt)),
                asyncio.create_task(fetch_from_claude(claude_system_prompt, claude_user_prompt)),
                # asyncio.create_task(fetch_from_gemini(gemini_prompt))
            ]

        # -------------------------
        # Wait for first completed
        # -------------------------
        provider, chatbot_response, elapsed_time = await pick_first_valid_response(tasks)

        logger.info(f"First valid response received from {provider} in {elapsed_time:.3f}s")

        # -------------------------
        # Topic analysis & session update
        # -------------------------
        topic_analysis = analyze_topics(chatbot_response)
        session.last_response = chatbot_response
        session.context = chatbot_response
        content = {
            "chatbot_response": chatbot_response,
            "provider": provider,
            "response_time_sec": round(elapsed_time, 3)
        }
        # If user asked for a document (PDF/CSV) for download, generate and add link
        doc_request = wants_document_download(request.query)
        if doc_request and (chatbot_response or "").strip():
            fmt, suggested_title = doc_request
            try:
                file_id, download_filename = generate_and_save_document(
                    chatbot_response, fmt, suggested_title, request.query
                )
                download_url = f"{base_url}/general/document/download/{file_id}?filename={quote(download_filename)}"
                content["document_download_url"] = download_url
                content["document_filename"] = download_filename
                content["document_type"] = fmt
                content["chatbot_response"] = format_chatbot_response_for_document(
                    chatbot_response, request.query, fmt, download_url, download_filename
                )
                logger.info(f"Generated {fmt} for download: {file_id}")
            except Exception as e:
                logger.warning(f"Document generation failed: {e}")
            log_response(logger, "POST /general", {
                "success": True, "provider": provider, "response_time_sec": round(elapsed_time, 3),
            "response_len": len(chatbot_response or ""),
        }, session_id)
        return StandardResponse(
            success=True,
            message=f"Response generated successfully",
            content=content,
            session_id=session_id,
            topic_analysis=topic_analysis,
            updated_history=session.history
        )
    except Exception as e:
        set_session_id(request.session_id if hasattr(request, 'session_id') else None)
        logger.error(f"[OUTPUT] endpoint=POST /general | error={str(e)}")
        logger.exception("Unexpected error in /general endpoint")
        raise HTTPException(
            status_code=500,
            detail="AI service temporarily unavailable"
        )


# -------------------------
# Query with attachment (file or image) – uses shared file_rag; does not touch rag_system
# -------------------------
@app.post("/general/query-with-attachment", response_model=StandardResponse)
async def process_query_with_attachment(
    req: Request,
    query: str = Form(...),
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(None),
    provider: Optional[str] = Form(None),
):
    """
    Accept a query + uploaded file (PDF, image, DOCX, TXT). Read file via file_rag,
    retrieve relevant chunks, and answer using same LLM flow as /general. No change to rag_system.
    """
    try:
        base_url = _get_base_url_for_request(req)
        if not file.filename or not file.filename.strip():
            raise HTTPException(status_code=400, detail="File is required")

        sid = session_id if session_id and session_id.strip() else str(uuid4())
        set_session_id(sid)
        log_request(logger, "POST /general/query-with-attachment", {
            "query": (query or "")[:200], "filename": file.filename, "provider": provider,
        }, sid)
        if sid not in session_data:
            session_data[sid] = SessionState()
        session = session_data[sid]
        session.history.append(query)
        if len(session.history) > 5:
            session.history.pop(0)

        file_id = str(uuid4())
        ext = os.path.splitext(file.filename)[1] or ""
        safe_name = f"{file_id}{ext}"
        save_path = os.path.join(ATTACHMENT_TEMP_DIR, safe_name)
        content = await file.read()
        with open(save_path, "wb") as f:
            f.write(content)

        try:
            proc = await file_rag_process_upload(
                save_path,
                file.filename,
                content_type=file.content_type,
                session_id=sid,
                file_id=file_id,
                openai_client=client,
            )
            ctx_result = await file_rag_get_context(sid, file_id, query, openai_client=client, top_k=5)
            context = (ctx_result.get("context") or "").strip()
            summary = (ctx_result.get("summary") or "").strip()
        finally:
            if os.path.isfile(save_path):
                try:
                    os.remove(save_path)
                except Exception:
                    pass

        gpt_prompt = create_prompt(query, session.history, attachment_context=context, attachment_summary=summary)
        claude_system_prompt, claude_user_prompt = create_claude_prompt(query, session.history, attachment_context=context, attachment_summary=summary)
        gemini_prompt = create_gemini_prompt(query, session.history, attachment_context=context, attachment_summary=summary)

        tasks = []
        if provider and provider.strip() and provider in ("gpt", "claude", "gemini"):
            if provider == "gpt":
                tasks.append(asyncio.create_task(fetch_from_gpt(gpt_prompt)))
            elif provider == "claude":
                tasks.append(asyncio.create_task(fetch_from_claude(claude_system_prompt, claude_user_prompt)))
            elif provider == "gemini":
                tasks.append(asyncio.create_task(fetch_from_gemini(gemini_prompt)))
        else:
            tasks = [
                asyncio.create_task(fetch_from_gpt(gpt_prompt)),
                asyncio.create_task(fetch_from_claude(claude_system_prompt, claude_user_prompt)),
            ]

        provider_used, chatbot_response, elapsed_time = await pick_first_valid_response(tasks)

        session.last_attachment_file_id = file_id  # so follow-up queries in same session can use this doc
        topic_analysis = analyze_topics(chatbot_response)
        session.last_response = chatbot_response
        session.context = chatbot_response
        resp_content = {
            "chatbot_response": chatbot_response,
            "provider": provider_used,
            "response_time_sec": round(elapsed_time, 3),
            "mode": "attachment",
        }
        doc_request = wants_document_download(query)
        if doc_request and (chatbot_response or "").strip():
            fmt, suggested_title = doc_request
            try:
                doc_file_id, download_filename = generate_and_save_document(
                    chatbot_response, fmt, suggested_title, query
                )
                download_url = f"{base_url}/general/document/download/{doc_file_id}?filename={quote(download_filename)}"
                resp_content["document_download_url"] = download_url
                resp_content["document_filename"] = download_filename
                resp_content["document_type"] = fmt
                resp_content["chatbot_response"] = format_chatbot_response_for_document(
                    chatbot_response, query, fmt, download_url, download_filename
                )
            except Exception as e:
                logger.warning(f"Document generation failed: {e}")
        log_response(logger, "POST /general/query-with-attachment", {
            "success": True, "provider": provider_used, "response_time_sec": round(elapsed_time, 3),
            "response_len": len(chatbot_response or ""), "mode": "attachment",
        }, sid)
        return StandardResponse(
            success=True,
            message="Response generated from attached document",
            content=resp_content,
            session_id=sid,
            topic_analysis=topic_analysis,
            updated_history=session.history,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[OUTPUT] endpoint=POST /general/query-with-attachment | error={str(e)}")
        raise HTTPException(status_code=500, detail="Attachment query failed")


# ============================================================================
# DOCUMENT DOWNLOAD (PDF / CSV from chatbot response)
# ============================================================================

@app.get("/general/document/download/{file_id}")
async def download_generated_document(file_id: str, filename: Optional[str] = None):
    """
    Serve a generated document (PDF or CSV) by file_id. Optional query param
    filename= suggests the save-as name (e.g. Process-Document-How-to-Read-a-Balance-Sheet.pdf).
    """
    path = get_document_path(file_id)
    if not path:
        raise HTTPException(status_code=404, detail="Document not found")
    ext = os.path.splitext(file_id)[1].lower()
    media_types = {".pdf": "application/pdf", ".csv": "text/csv"}
    media_type = media_types.get(ext, "application/octet-stream")
    # Use requested filename for Content-Disposition so browser suggests proper name
    disposition_filename = filename if filename and re.match(r"^[a-zA-Z0-9_.\-\s]+$", filename) else file_id
    return FileResponse(path, filename=disposition_filename, media_type=media_type)


# ============================================================================
# IMAGE GENERATION & EDITING ENDPOINTS
# ============================================================================

class ImageGenerationRequest(BaseModel):
    """Request model for image generation"""
    prompt: str
    session_id: Optional[str] = Field(default_factory=lambda: str(uuid4()))


class ImageEditingRequest(BaseModel):
    """Request model for image editing"""
    prompt: str  # Description of what to edit
    session_id: Optional[str] = Field(default_factory=lambda: str(uuid4()))


class ImageResponse(BaseModel):
    """Response model for image operations"""
    success: bool
    message: str
    image_urls: List[str] = []
    image_paths: List[str] = []  # Local saved paths
    revised_prompt: Optional[str] = None 
    session_id: str
    operation: str  # "generate" or "edit"


async def download_image(image_url: str, timeout: int = 30) -> bytes:
    """Download image from URL"""
    try:
        response = requests.get(image_url, timeout=timeout)
        response.raise_for_status()
        return response.content
    except Exception as e:
        logger.error(f"Failed to download image from {image_url}: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to download image: {e}")


def save_image_locally(image_data: bytes, prefix: str = "generated") -> str:
    """Save image data to local directory and return path"""
    try:
        image_id = str(uuid4())[:8]
        filename = f"{prefix}_{image_id}.png"
        filepath = os.path.join(IMAGE_STORAGE_DIR, filename)
        with open(filepath, "wb") as f:
            f.write(image_data)
        logger.info(f"Image saved locally: {filepath}")
        return filepath
    except Exception as e:
        logger.error(f"Failed to save image locally: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to save image: {e}")


def validate_image_url(url: str) -> bool:
    """Validate if URL is a valid image URL"""
    try:
        response = requests.head(url, timeout=5, allow_redirects=True)
        content_type = response.headers.get("content-type", "")
        return response.status_code == 200 and "image" in content_type
    except Exception as e:
        logger.warning(f"Image URL validation failed: {e}")
        return False


@app.post("/general/image/generate", response_model=ImageResponse)
async def generate_image(request: ImageGenerationRequest):
    """
    Generate an image based on user prompt using gpt-image-1.5.
    Saves generated image locally and returns URLs.
    """
    try:
        if not request.prompt or not request.prompt.strip():
            raise HTTPException(status_code=400, detail="Prompt is required")
        
        session_id = request.session_id
        if not session_id:
            session_id = str(uuid4())
        set_session_id(session_id)
        log_request(logger, "POST /general/image/generate", {
            "prompt": (request.prompt or "")[:200], "session_id": session_id,
        }, session_id)
        if session_id not in session_data:
            session_data[session_id] = SessionState()
        
        session = session_data[session_id]
        session.history.append(f"Image generation: {request.prompt}")
        if len(session.history) > 10:
            session.history.pop(0)
        
        logger.info(f"Generating image with prompt: {request.prompt}")
        
        # Call gpt-image-1.5 via OpenAI API
        response = await client.images.generate(
            model="gpt-image-1.5",
            prompt=request.prompt,
            size="1024x1024",
            quality="auto",
            n=1,
        )
        
        logger.info(f"Raw response: {response}")
        
        image_urls = []
        image_paths = []
        revised_prompt = None
        
        # Process generated images
        if not hasattr(response, 'data') or not response.data:
            logger.error("No data in response")
            raise HTTPException(status_code=500, detail="No images in response")
        
        for idx, img_data in enumerate(response.data):
            img_url = None
            img_bytes = None
            image_id = str(uuid4())[:8]
            
            # Try to get URL from response
            if hasattr(img_data, 'url') and img_data.url:
                img_url = img_data.url
                logger.info(f"Got image URL from response: {img_url}")
            
            # Try to get base64 encoded image
            elif hasattr(img_data, 'b64_json') and img_data.b64_json:
                try:
                    img_bytes = base64.b64decode(img_data.b64_json)
                    logger.info(f"Decoded base64 image, size: {len(img_bytes)} bytes")
                except Exception as e:
                    logger.error(f"Failed to decode base64: {e}")
            
            # Download image if URL exists
            if img_url and img_url != "None":
                logger.info(f"Downloading image from URL: {img_url}")
                try:
                    img_bytes = await download_image(img_url)
                    logger.info(f"Successfully downloaded image, size: {len(img_bytes)} bytes")
                except Exception as e:
                    logger.error(f"Failed to download from URL: {e}")
                    img_url = None  # Mark URL as invalid
            
            # Save locally if we have bytes
            if img_bytes:
                try:
                    local_filename = f"generated_{image_id}.png"
                    local_path = os.path.join(IMAGE_STORAGE_DIR, local_filename)                                        
                    
                    with open(local_path, "wb") as f:
                        f.write(img_bytes)
                    
                    image_paths.append(local_path)
                    
                    # Create downloadable URL for the locally saved image
                    download_url = f"{BASE_URL}/general/image/{local_filename}"
                    image_urls.append(download_url)
                    
                    logger.info(f"Saved image locally: {local_path}")
                    logger.info(f"Downloadable URL: {download_url}")
                    
                except Exception as e:
                    logger.error(f"Failed to save locally: {e}")
                    continue
            
            # Get revised prompt if available
            if hasattr(img_data, 'revised_prompt') and img_data.revised_prompt:
                revised_prompt = img_data.revised_prompt
        
        if not image_urls and not image_paths:
            logger.error("Failed to process any images")
            raise HTTPException(status_code=500, detail="Failed to process images")
        
        # Update session gallery
        session.image_gallery.extend([
            {"url": url, "path": path, "type": "generated", "timestamp": datetime.now().isoformat()}
            for url, path in zip(image_urls, image_paths)
        ])
        if len(session.image_gallery) > 20:
            session.image_gallery = session.image_gallery[-20:]
        
        logger.info(f"Successfully generated {len(image_urls)} image(s)")
        log_response(logger, "POST /general/image/generate", {
            "success": True, "image_count": len(image_urls), "session_id": session_id,
        }, session_id)
        return ImageResponse(
            success=True,
            message=f"Successfully generated {len(image_urls)} image(s)",
            image_urls=image_urls,
            image_paths=image_paths,
            revised_prompt=revised_prompt,
            session_id=session_id,
            operation="generate"
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in image generation: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Image generation failed: {str(e)}")


@app.post("/general/image/edit", response_model=ImageResponse)
async def edit_image(
    prompt: str = Form(...),
    image: UploadFile = File(...),
    session_id: Optional[str] = Form(None),
):
    """
    Edit an image with gpt-image-1.5 inpainting capability.
    Upload an image file and provide a description of edits to make.
    
    Example:
    {
        "prompt": "Change the sky to deep blue with stars",
        "image": <file>,
        "session_id": optional
    }
    """
    try:
        if not prompt or not prompt.strip():
            raise HTTPException(status_code=400, detail="Edit prompt is required")
        
        if not image or not image.filename:
            raise HTTPException(status_code=400, detail="Image file is required")
        
        # Validate session
        sid = session_id if session_id and session_id.strip() else str(uuid4())
        if sid not in session_data:
            session_data[sid] = SessionState()
        
        session = session_data[sid]
        session.history.append(f"Image edit: {prompt}")
        if len(session.history) > 10:
            session.history.pop(0)
        
        logger.info(f"Editing image with prompt: {prompt}")
        
        # Read uploaded image file
        image_content = await image.read()
        image_data = image_content
        
        # Save source image locally
        source_path = save_image_locally(image_data, prefix="source")
        
        # Prepare image for DALL-E inpainting
        if PIL_AVAILABLE:
            source_image = Image.open(source_path)
            # Ensure image is in RGB mode
            if source_image.mode != "RGB":
                source_image = source_image.convert("RGB")
            
            # Resize to standard size for editing
            target_size = (1024, 1024)
            
            if source_image.size != target_size:
                source_image = source_image.resize(target_size, Image.Resampling.LANCZOS)
            
            # Create a default mask (all white = edit entire image)
            mask_image = Image.new("L", target_size, 255)
            
            # Save prepared images
            source_img_bytes = BytesIO()
            source_image.save(source_img_bytes, format="PNG")
            source_path = save_image_locally(source_img_bytes.getvalue(), prefix="prepared")
            
            mask_img_bytes = BytesIO()
            mask_image.save(mask_img_bytes, format="PNG")
            mask_path = save_image_locally(mask_img_bytes.getvalue(), prefix="mask")
        else:
            logger.warning("PIL not available; using raw image data")
            mask_path = None
        
        # Call DALL-E inpainting (edit) endpoint
        try:
            with open(source_path, "rb") as img_file:
                mask_file = None
                if mask_path:
                    mask_file = open(mask_path, "rb")
                
                try:
                    response = await client.images.edit(
                        image=img_file,
                        mask=mask_file,
                        prompt=prompt,
                        model="gpt-image-1.5",
                        size="1024x1024",
                        quality="auto",
                        n=1,
                    )
                finally:
                    if mask_file:
                        mask_file.close()
        except Exception as e:
            logger.error(f"Image editing failed: {e}")
            raise HTTPException(status_code=500, detail=f"Image editing failed: {str(e)}")
        
        edited_urls = []
        edited_paths = []
        revised_prompt = None
        
        # Process edited images - same as generate endpoint
        if not hasattr(response, 'data') or not response.data:
            logger.error("No data in edit response")
            raise HTTPException(status_code=500, detail="No images in response")
        
        for idx, img_data in enumerate(response.data):
            img_url = None
            img_bytes = None
            image_id = str(uuid4())[:8]
            
            # Try to get URL from response
            if hasattr(img_data, 'url') and img_data.url:
                img_url = img_data.url
                logger.info(f"Got edited image URL from response: {img_url}")
            
            # Try to get base64 encoded image
            elif hasattr(img_data, 'b64_json') and img_data.b64_json:
                try:
                    img_bytes = base64.b64decode(img_data.b64_json)
                    logger.info(f"Decoded base64 edited image, size: {len(img_bytes)} bytes")
                except Exception as e:
                    logger.error(f"Failed to decode base64: {e}")
            
            # Download image if URL exists
            if img_url and img_url != "None":
                logger.info(f"Downloading edited image from URL: {img_url}")
                try:
                    img_bytes = await download_image(img_url)
                    logger.info(f"Successfully downloaded edited image, size: {len(img_bytes)} bytes")
                except Exception as e:
                    logger.error(f"Failed to download from URL: {e}")
                    img_url = None  # Mark URL as invalid
            
            # Save locally if we have bytes
            if img_bytes:
                try:
                    local_filename = f"edited_{image_id}.png"
                    local_path = os.path.join(IMAGE_STORAGE_DIR, local_filename)
                    
                    with open(local_path, "wb") as f:
                        f.write(img_bytes)
                    
                    edited_paths.append(local_path)
                    
                    # Create downloadable URL for the locally saved image
                    download_url = f"{BASE_URL}/general/image/{local_filename}"
                    edited_urls.append(download_url)
                    
                    logger.info(f"Saved edited image locally: {local_path}")
                    logger.info(f"Downloadable URL: {download_url}")
                    
                except Exception as e:
                    logger.error(f"Failed to save edited image locally: {e}")
                    continue
            
            # Get revised prompt if available
            if hasattr(img_data, 'revised_prompt') and img_data.revised_prompt:
                revised_prompt = img_data.revised_prompt
        
        if not edited_urls and not edited_paths:
            logger.error("Failed to process any edited images")
            raise HTTPException(status_code=500, detail="Failed to process images")
        
        # Update session gallery
        session.image_gallery.extend([
            {"url": url, "path": path, "type": "edited", "timestamp": datetime.now().isoformat()}
            for url, path in zip(edited_urls, edited_paths)
        ])
        if len(session.image_gallery) > 20:
            session.image_gallery = session.image_gallery[-20:]
        
        # Set as current image
        if edited_urls:
            session.current_image = edited_urls[0]
        
        logger.info(f"Successfully edited image, created {len(edited_urls)} variation(s)")
        
        return ImageResponse(
            success=True,
            message=f"Successfully edited image, created {len(edited_urls)} variation(s)",
            image_urls=edited_urls,
            image_paths=edited_paths,
            revised_prompt=revised_prompt,
            session_id=sid,
            operation="edit"
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in image editing: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Image editing failed: {str(e)}")


@app.get("/general/image/gallery/{session_id}")
async def get_image_gallery(session_id: str):
    """
    Retrieve all images in a session's gallery.
    """
    try:
        if session_id not in session_data:
            raise HTTPException(status_code=404, detail="Session not found")
        
        session = session_data[session_id]
        return {
            "success": True,
            "session_id": session_id,
            "gallery": session.image_gallery,
            "total_images": len(session.image_gallery),
            "current_image": session.current_image
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving gallery: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve gallery")


@app.get("/general/image/{image_filename}")
async def get_generated_image(image_filename: str):
    """
    Retrieve a locally stored generated/edited image.
    """
    try:
        filepath = os.path.join(IMAGE_STORAGE_DIR, image_filename)
        
        # Security check: ensure path is within IMAGE_STORAGE_DIR
        real_path = os.path.realpath(filepath)
        base_path = os.path.realpath(IMAGE_STORAGE_DIR)
        
        if not real_path.startswith(base_path):
            raise HTTPException(status_code=403, detail="Access denied")
        
        if not os.path.isfile(filepath):
            raise HTTPException(status_code=404, detail="Image not found")
        
        return FileResponse(filepath, media_type="image/png")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving image: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve image")
