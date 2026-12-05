import os
import asyncio
import logging
import re
from uuid import uuid4
from typing import Literal, Optional, List, Dict
import time
from fastapi import FastAPI, HTTPException
from logging_config import get_logger, set_session_id, log_request, log_response
from ai_utils import pick_first_valid_response
from pydantic import BaseModel, Field, field_validator
from dotenv import load_dotenv

import gensim
from gensim import corpora
from gensim.models import LdaModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

from openai import AsyncOpenAI
import uvicorn

from claude_engine import claude_client
from anthropic import RateLimitError, APIError, APITimeoutError

from gemini_engine import gemini_client, ENABLE_GEMINI
from google.api_core.exceptions import ResourceExhausted, DeadlineExceeded, GoogleAPIError



# -------------------- SETUP --------------------
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = get_logger("Code Crafter")

# Dynamic fastest provider
FASTEST_PROVIDER = "gpt"  # default
LAST_LATENCY_CHECK = 0
LATENCY_CHECK_INTERVAL = 300  # 5 minutes

client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY missing")

app = FastAPI(title="Code Generator API", version="1.0.0")

# -------------------- MODELS --------------------
class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = Field(default_factory=lambda: str(uuid4()))
    provider: Optional[Literal["gpt", "claude", "gemini", "google"]] = None
    instant_thinking: Optional[bool] = False

    @field_validator("provider", mode="before")
    def validate_provider(cls, v):
        if v is None or str(v).strip() == "":
            return None   # 🔥 IMPORTANT
        if v not in ["gpt", "claude", "gemini", "google"]:
            raise ValueError("provider must be gpt / claude / gemini / google")
        return v

class StandardResponse(BaseModel):
    success: bool
    message: str
    content: Dict
    session_id: str
    topic_analysis: Dict
    updated_history: List[str]

class SessionState(BaseModel):
    history: List[str] = Field(default_factory=list)
    last_response: str = ""

session_data: Dict[str, SessionState] = {}

# -------------------- GREETING DETECTION (LLM-generated response for hi/hello) --------------------
CODE_GREETING_FALLBACK = (
    "Hello! I'm here to help with code convertor. Upload your code and I'll convert it to a different language for you!"
)

_GREETING_SYSTEM = "You are a friendly assistant. The user just said a greeting (e.g. hi, hello, hey). Reply in 1-2 short sentences: greet them back and briefly say what you can help with. Be warm and concise. No lists, no code, no markdown."

_GREETING_DETECT_PROMPT = """You are a classifier. Decide if the user message is ONLY a greeting or small talk with no specific question, request, or task.

Say YES if the message is:
- A greeting (hi, hello, hey, hlo, helo, helloo, good morning, etc.) including common typos or short forms
- Small talk only (how are you, what's up, etc.)
- Short and clearly just saying hello

Say NO if the message asks for something specific, contains a real question, or requests a task (e.g. "write code for X", "how do I...").

Reply with exactly one word: YES or NO."""


async def _is_greeting_llm_async(text: str) -> bool:
    """Use LLM to detect if message is only a greeting. Falls back to rule-based _is_greeting on failure."""
    if not text or not text.strip():
        return False
    try:
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            max_tokens=15,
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
    """Ask LLM for a short greeting reply. Falls back to static message on failure."""
    try:
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.7,
            max_tokens=150,
            messages=[
                {"role": "system", "content": f"{_GREETING_SYSTEM}\n\nYour role: {service_context}"},
                {"role": "user", "content": f"User said: {user_message}"},
            ],
        )
        text = (response.choices[0].message.content or "").strip()
        return text if text else CODE_GREETING_FALLBACK
    except Exception:
        return CODE_GREETING_FALLBACK


def _normalize_repeated_chars(s: str) -> str:
    """Collapse repeated letters so 'hiiii' -> 'hi'."""
    return re.sub(r"(.)\1+", r"\1", s)


def _is_greeting(text: str) -> bool:
    """True if the query looks like a greeting (hi, hello, etc.) with no real question. Fallback when LLM detection fails."""
    if not text or not text.strip():
        return False
    t = text.strip().lower()
    t_norm = _normalize_repeated_chars(t)
    # Include common typos: hlo, helo, helloo, etc.
    greetings = (
        "hi", "hello", "hey", "helo", "hlo", "hola", "good morning", "good afternoon", "good evening",
        "good day", "howdy", "greetings", "hi there", "hello there", "hey there",
        "how are you", "what's up", "whats up", "how do you do",
    )
    if t_norm in greetings:
        return True
    words = set(_normalize_repeated_chars(w.rstrip("?!.,")) for w in t.split())
    if not words:
        return False
    if words.issubset({"hi", "hello", "hey", "helo", "hlo", "there", "how", "are", "you", "whats", "what", "up", "doing"}):
        return len(words) <= 6
    return False


# -------------------- TITLE AND LANGUAGE EXTRACTION --------------------
def extract_title_from_response(text: str) -> str:
    """Extract the title line from LLM response (first line after 'Title:'). No fallback."""
    if not text or not text.strip():
        return ""
    lower = text.lower()
    idx = lower.find("title:")
    if idx >= 0:
        after = text[idx + 6:].lstrip()
        lines = [ln.strip() for ln in after.split("\n") if ln.strip()]
        if lines and "method" not in lines[0].lower() and "explanation" not in lines[0].lower():
            return lines[0]
    return ""


def extract_language_from_response(text: str, query: str) -> str:
    """Extract programming language from LLM response or infer from query/code. No fallback."""
    if not text or not text.strip():
        return ""
    
    # Common programming languages
    languages = {
        "python", "javascript", "js", "typescript", "ts", "java", "c++", "cpp", "c#", "csharp",
        "go", "golang", "rust", "php", "ruby", "swift", "kotlin", "scala", "r", "matlab",
        "html", "css", "sql", "bash", "shell", "powershell", "dart", "perl", "lua"
    }
    
    # First, try to find "Language:" field in response
    lower = text.lower()
    lang_idx = lower.find("language:")
    if lang_idx >= 0:
        after = text[lang_idx + 9:].lstrip()
        first_line = after.split("\n")[0].strip().lower()
        # Check if it's a valid language name using whole-word matching
        for lang in languages:
            pattern = r"\b" + re.escape(lang) + r"\b"
            if re.search(pattern, first_line):
                return lang.upper() if lang in ["js", "ts", "cpp", "c#"] else lang.title()
    
    # Try to infer from code blocks or common patterns
    text_lower = text.lower()
    query_lower = query.lower()
    
    # Check query first
    for lang in languages:
        if lang in query_lower:
            return lang.title() if lang not in ["js", "ts", "cpp", "c#"] else lang.upper()
    
    # Check response text for language indicators
    for lang in languages:
        if lang in text_lower:
            # Make sure it's not part of another word
            pattern = r'\b' + re.escape(lang) + r'\b'
            if re.search(pattern, text_lower):
                return lang.title() if lang not in ["js", "ts", "cpp", "c#"] else lang.upper()
    
    # Check for code block language hints (```python, ```javascript, etc.)
    code_block_pattern = r'```(\w+)'
    matches = re.findall(code_block_pattern, text_lower)
    if matches:
        lang_hint = matches[0]
        for lang in languages:
            if lang in lang_hint:
                return lang.title() if lang not in ["js", "ts", "cpp", "c#"] else lang.upper()
    
    return ""


# -------------------- TOPIC ANALYSIS --------------------
def analyze_topics(text: str) -> Dict:
    try:
        tokens = [gensim.utils.simple_preprocess(text)]
        dictionary = corpora.Dictionary(tokens)
        corpus = [dictionary.doc2bow(t) for t in tokens]

        lda = LdaModel(corpus, num_topics=2, id2word=dictionary, passes=10)
        lda_topics = lda.print_topics(num_words=4)

        vectorizer = TfidfVectorizer(stop_words="english", max_features=50)
        tfidf = vectorizer.fit_transform([text])

        lsa = TruncatedSVD(n_components=2)
        lsa_vec = lsa.fit_transform(tfidf)[0]

        return {
            "lda_topics": lda_topics,
            "lsa_components": lsa_vec.tolist()
        }
    except Exception:
        return {"lda_topics": [], "lsa_components": []}

# -------------------- PROMPT --------------------
def build_code_prompt(query: str, history: List[str], retry: int) -> str:
    history_block = "\n".join(history[-3:])

    retry_hint = "" if retry == 0 else (
        f"\nRETRY ATTEMPT {retry}:\n"
        f"- Fix bugs\n"
        f"- Improve correctness\n"
        f"- Follow best practices\n"
    )

    return f"""
SYSTEM ROLE (STRICT):
You are a PROFESSIONAL CODE GENERATION ASSISTANT.

PRIMARY GOAL:
Generate code that clearly solves the user's requirement
using multiple valid approaches when possible.

MANDATORY OUTPUT STRUCTURE (FOLLOW EXACTLY):

Title:
<Exactly one short line summarizing what the code does – this line alone will be used as the response title. No extra text under Title.>

Language:
<The programming language name (e.g., Python, JavaScript, Java, C++, etc.) – this will be used to display the language badge.>

Method 1 – using <technique / library / approach>:
Explanation:
1–2 short lines explaining when and why this method is used.
Code:
(Provide clean, focused code snippet)

Method 2 – using <technique / library / approach>:
Explanation:
1–2 short lines.
Code:
(Code snippet)

Method 3 – using <technique / library / approach>:
Explanation:
1–2 short lines.
Code:
(Code snippet)

STRICT RULES:
- Output EXACTLY this structure
- Maximum 3 methods, never more
- Code is mandatory for each method
- No greetings, no conversational text
- No markdown formatting
- No tables, no bullet points
- No excessive explanation
- No boilerplate unless required
- Do NOT add anything outside this structure

INPUT VALIDATION:
If the request is not code-related, output ONLY:
"This endpoint is strictly for code generation requests."

CONTEXT (PREVIOUS QUERIES):
{history_block}

CURRENT CODE REQUEST:
{query}

{retry_hint}

QUALITY BAR:
- Production-quality code
- Secure, optimized, and readable
- Follow best practices
""".strip()


# -------------------- OPENAI CALL --------------------
async def generate_code_gpt(prompt: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            response = await client.responses.create(
                model="gpt-4o-mini",
                input=prompt,
                temperature=0.3 + (attempt * 0.1),
                max_output_tokens=1200
            )
            usage = response.usage

            input_tokens = usage.input_tokens
            output_tokens = usage.output_tokens
            total_tokens = usage.total_tokens

            logger.info(
                f"GPT Tokens → input={input_tokens}, output={output_tokens}, total={total_tokens}"
            )
            return response.output_text.strip()
        except Exception as e:
            if attempt == retries - 1:
                raise
            await asyncio.sleep(2 ** attempt)

async def generate_code_claude(prompt: str, retries: int = 3) -> str:
    for attempt in range(retries):
        try:
            response = await claude_client.chat(
                system_prompt="You are a code generation engine. Follow instructions strictly.",
                user_prompt=prompt,
                temperature=0.3 + (attempt * 0.1),
                max_retries=1
            )
            logger.info(f"Claude response received on attempt {attempt + 1}")
            # claude_client.chat() returns a dict with "text" and "usage" keys
            if isinstance(response, dict):
                input_tokens = response["usage"].input_tokens
                output_tokens = response["usage"].output_tokens
                text = response["text"]
            else:
                # Fallback for string response (shouldn't happen but safe)
                text = str(response)
                input_tokens = 0
                output_tokens = 0

            logger.info(
                f"Claude Tokens → input={input_tokens}, output={output_tokens}"
            )
            return text.strip()
        except (RateLimitError, APIError, APITimeoutError) as e:
            if attempt == retries - 1:
                raise
            await asyncio.sleep(2 ** attempt)

async def generate_code_gemini(prompt: str, retries: int = 3) -> str:   
    for attempt in range(retries):
        try:
            response = await gemini_client.chat(
                system_prompt="You are a code generation engine. Follow instructions strictly.",
                user_prompt=prompt,
                temperature=0.3 + (attempt * 0.1),
                max_retries=1
            )
            return response.strip()
        except (ResourceExhausted, DeadlineExceeded, GoogleAPIError) as e:
            if attempt == retries - 1:
                raise
            await asyncio.sleep(2 ** attempt)

# -------------------------------
# Latency Measurement Functions
# -------------------------------

# async def measure_latency_openai(prompt: str = "Ping") -> float:
#     start = time.time()
#     try:
#         # Run synchronous OpenAI call in a separate thread to make it async-safe
#         response = await client.responses.create(
#             model="gpt-4o-mini",
#             input=prompt,
#             temperature=0,
#             max_output_tokens=20
#         )
#         latency = time.time() - start
#         logger.info(f"OpenAI latency: {latency:.3f}s")
#         return latency

#     except Exception as e:
#         logger.warning(f"OpenAI request failed during latency check: {e}")
#         return float('inf')  # treat failure as infinite latency

# async def measure_latency_claude(system_prompt: str, user_prompt: str) -> float:
#     start = time.time()
#     logger.info("Starting Claude latency measurement")
#     try:
#         await claude_client.chat(
#             system_prompt=system_prompt,
#             user_prompt=user_prompt,
#             temperature=0,
#             max_retries=1  # just a ping
#         )
#         elapsed = time.time() - start
#         logger.info(f"Claude latency measured: {elapsed:.3f}s")
#         return elapsed
#     except Exception as e:
#         logger.warning(f"Claude latency check failed: {str(e)}")
#         return float('inf')
    
# async def measure_latency_gemini(system_prompt: str, user_prompt: str) -> float:
#     start = time.time()
#     logger.info("Starting Gemini latency measurement")
#     try:
#         await gemini_client.chat(
#             system_prompt=system_prompt,
#             user_prompt=user_prompt,
#             temperature=0,
#             max_retries=1  # just a ping
#         )
#         elapsed = time.time() - start
#         logger.info(f"Gemini latency measured: {elapsed:.3f}s")
#         return elapsed
#     except Exception as e:
#         logger.warning(f"Gemini latency check failed: {str(e)}")
#         return float('inf')

# async def select_fastest_service():
#     global FASTEST_PROVIDER, LAST_LATENCY_CHECK
#     now = time.time()

#     # test_prompt = "Hello, just measuring latency."
#     test_prompt = "ping"

#     claude_latency = await measure_latency_claude(test_prompt, test_prompt)
#     gpt_latency = await measure_latency_openai(test_prompt)
#     gemini_latency = await measure_latency_gemini(test_prompt, test_prompt)

#     latencies = {
#         "claude": claude_latency,
#         "gpt": gpt_latency,
#         "gemini": gemini_latency
#     }

#     # Pick the provider with minimum latency
#     FASTEST_PROVIDER = min(latencies, key=latencies.get)
#     LAST_LATENCY_CHECK = now

#     logger.info(
#         f"Fastest provider updated: {FASTEST_PROVIDER} "
#         f"(Claude={claude_latency:.3f}s, "
#         f"GPT={gpt_latency:.3f}s, "
#         f"Gemini={gemini_latency:.3f}s)"
#     )


async def fetch_code_gpt(prompt: str):
    start = time.perf_counter()
    try:
        result = await generate_code_gpt(prompt)
        return "gpt", result, time.perf_counter() - start
    except Exception as e:
        return "gpt", f"Error: {e}", time.perf_counter() - start


async def fetch_code_claude(prompt: str):
    start = time.perf_counter()
    try:
        result = await generate_code_claude(prompt)
        return "claude", result, time.perf_counter() - start
    except Exception as e:
        return "claude", f"Error: {e}", time.perf_counter() - start


async def fetch_code_gemini(prompt: str):
    start = time.perf_counter()
    try:
        result = await generate_code_gemini(prompt)
        return "gemini", result, time.perf_counter() - start
    except Exception as e:
        return "gemini", f"Error: {e}", time.perf_counter() - start


# -------------------- INSTANT THINKING FUNCTIONS --------------------
def build_code_prompt_instant_thinking(query: str, history: List[str]) -> str:
    """Optimized prompt for instant thinking mode - concise and fast"""
    history_block = "\n".join(history[-2:]) if history else ""
    
    return f"""INSTANT THINKING MODE - Code Generation

Start your response with exactly:
Title:
<One short line summarizing the user request – this will be used as the response title.>

Language:
<The programming language name (e.g., Python, JavaScript, Java, C++, etc.) – this will be used to display the language badge.>

Then your answer.

QUERY TYPE:
- CASUAL: Respond naturally (1-2 sentences). NO code.
- CODE REQUEST: Provide 1-2 quick code solutions (50-150 words max).

RULES:
- Prioritize speed
- For code: Show 1-2 methods max with brief explanation
- Keep code snippets concise
- No excessive structure

CONTEXT:
{history_block}

REQUEST: {query}

Provide quick code solution:"""


async def generate_code_gpt_instant_thinking(prompt: str) -> str:
    """Optimized GPT for instant thinking"""
    try:
        response = await client.responses.create(
            model="gpt-4o-mini",
            input=prompt,
            temperature=0.2,
            max_output_tokens=300
        )
        return response.output_text.strip()
    except Exception as e:
        logger.error(f"GPT instant thinking error: {e}")
        raise


async def generate_code_claude_instant_thinking(prompt: str) -> str:
    """Optimized Claude for instant thinking"""
    try:
        response = await claude_client.chat(
            system_prompt="You are a code generation engine. Provide quick, concise code solutions.",
            user_prompt=prompt,
            temperature=0.2,
            max_tokens=300,
            max_retries=1
        )
        return response["text"].strip() if isinstance(response, dict) else response.strip()
    except Exception as e:
        logger.error(f"Claude instant thinking error: {e}")
        raise


async def generate_code_gemini_instant_thinking(prompt: str) -> str:
    """Optimized Gemini for instant thinking"""
    try:
        response = await gemini_client.chat(
            system_prompt="You are a code generation engine. Provide quick, concise code solutions.",
            user_prompt=prompt,
            temperature=0.2,
            max_tokens=300,
            max_retries=1
        )
        return response.strip()
    except Exception as e:
        logger.error(f"Gemini instant thinking error: {e}")
        raise


async def fetch_code_gpt_instant_thinking(prompt: str):
    start = time.perf_counter()
    try:
        result = await generate_code_gpt_instant_thinking(prompt)
        return "gpt", result, time.perf_counter() - start
    except Exception as e:
        return "gpt", f"Error: {e}", time.perf_counter() - start


async def fetch_code_claude_instant_thinking(prompt: str):
    start = time.perf_counter()
    try:
        result = await generate_code_claude_instant_thinking(prompt)
        return "claude", result, time.perf_counter() - start
    except Exception as e:
        return "claude", f"Error: {e}", time.perf_counter() - start


async def fetch_code_gemini_instant_thinking(prompt: str):
    start = time.perf_counter()
    try:
        result = await generate_code_gemini_instant_thinking(prompt)
        return "gemini", result, time.perf_counter() - start
    except Exception as e:
        return "gemini", f"Error: {e}", time.perf_counter() - start


# -------------------- API --------------------
@app.post("/generate-code", response_model=StandardResponse)
async def generate_code_api(request: QueryRequest):
    try:
        session_id = request.session_id
        set_session_id(session_id)
        log_request(logger, "POST /generate-code", {
            "query": (request.query or "")[:300], "provider": request.provider,
            "instant_thinking": request.instant_thinking, "session_id": session_id,
        }, session_id)
        session = session_data.setdefault(
            request.session_id, SessionState()
        )

        session.history.append(request.query)
        session.history = session.history[-5:]

        # Greeting: LLM-based detection, then LLM-generated friendly intro
        if await _is_greeting_llm_async(request.query or ""):
            greeting_content = await _get_greeting_response_async(
                "Code generation assistant. You help users by generating code based on what they want to build or the problem they describe.",
                request.query or "",
            )
            log_response(logger, "POST /generate-code", {"success": True, "greeting": True, "session_id": session_id}, session_id)
            return StandardResponse(
                success=True,
                message="Greeting acknowledged",
                content={
                    "chatbot_response": greeting_content,
                    "generated_code": "",
                    "title": "",
                    "language": "",
                    "provider": None,
                },
                session_id=session_id,
                topic_analysis={},
                updated_history=session.history
            )

        # Check for instant thinking mode
        if request.instant_thinking:
            logger.info(f"Instant thinking mode activated for provider: {request.provider}")
            prompt = build_code_prompt_instant_thinking(request.query, session.history)
            tasks = []
            
            if request.provider:
                if request.provider == "gpt":
                    tasks.append(asyncio.create_task(fetch_code_gpt_instant_thinking(prompt)))
                elif request.provider == "claude":
                    tasks.append(asyncio.create_task(fetch_code_claude_instant_thinking(prompt)))
                elif request.provider == "gemini":
                    # If Gemini is disabled, fall back to GPT
                    if not ENABLE_GEMINI:
                        logger.warning("Gemini is disabled, falling back to GPT for instant thinking")
                        tasks.append(asyncio.create_task(fetch_code_gpt_instant_thinking(prompt)))
                    else:
                        tasks.append(asyncio.create_task(fetch_code_gemini_instant_thinking(prompt)))
            else:
                tasks = [
                    asyncio.create_task(fetch_code_gpt_instant_thinking(prompt)),
                    asyncio.create_task(fetch_code_claude_instant_thinking(prompt)),
                ]
                # Only include Gemini if enabled
                if ENABLE_GEMINI:
                    tasks.append(asyncio.create_task(fetch_code_gemini_instant_thinking(prompt)))
            
            provider_used, code, elapsed = await pick_first_valid_response(tasks)
            if isinstance(code, str) and code.startswith("Error:"):
                raise Exception(f"Instant thinking code generation failed: {code}")
            provider = provider_used
            
            session.last_response = code
            topic_analysis = analyze_topics(code)
            title = extract_title_from_response(code)
            language = extract_language_from_response(code, request.query)
            log_response(logger, "POST /generate-code", {
                "success": True, "mode": "instant_thinking", "provider": provider,
                "response_time_sec": round(elapsed, 3), "session_id": request.session_id,
            }, request.session_id)
            return StandardResponse(
                success=True,
                message=f"Instant thinking code generated successfully using {provider}",
                content={
                    "title": title,
                    "language": language,
                    "generated_code": code,
                    "provider": provider,
                    "response_time_sec": round(elapsed, 3),
                    "mode": "instant_thinking"
                },
                session_id=request.session_id,
                topic_analysis=topic_analysis,
                updated_history=session.history
            )

        code = None
        provider = None
        elapsed = None

        for retry in range(3):
            prompt = build_code_prompt(request.query, session.history, retry)
            tasks = []

            if request.provider:
                # 🔒 User explicitly selected a provider
                if request.provider == "gpt":
                    tasks.append(
                        asyncio.create_task(fetch_code_gpt(prompt))
                    )

                elif request.provider == "claude":
                    tasks.append(
                        asyncio.create_task(
                            fetch_code_claude(
                                prompt
                            )
                        )
                    )

                elif request.provider == "gemini":
                    tasks.append(
                        asyncio.create_task(fetch_code_gemini(prompt))
                    )
            else:
                tasks = [
                    asyncio.create_task(fetch_code_gpt(prompt)),
                    asyncio.create_task(fetch_code_claude(prompt)),
                    # asyncio.create_task(fetch_code_gemini(prompt)),
                ]

            provider_used, code, elapsed = await pick_first_valid_response(tasks)
            
            if isinstance(code, str) and not code.startswith("Error:"):
                provider = provider_used
                break
            
            logger.warning(f"Attempt {retry + 1} failed, trying next retry...")

        if isinstance(code, str) and code.startswith("Error:"):
            raise Exception(f"All providers failed: {code}")

        session.last_response = code
        topic_analysis = analyze_topics(code)
        title = extract_title_from_response(code)
        language = extract_language_from_response(code, request.query)

        logger.info(f"Code generated by {provider} in {elapsed:.3f}s")
        log_response(logger, "POST /generate-code", {
            "success": True, "provider": provider, "response_time_sec": round(elapsed, 3),
            "session_id": request.session_id,
        }, request.session_id)
        return StandardResponse(
            success=True,
            message=f"Code generated successfully using {provider}",
            content={
                "title": title,
                "language": language,
                "generated_code": code,
                "provider": provider,
                "response_time_sec": round(elapsed, 3)
            },
            session_id=request.session_id,
            topic_analysis=topic_analysis,
            updated_history=session.history
        )

    except Exception as e:
        set_session_id(getattr(request, "session_id", None))
        logger.error(f"[OUTPUT] endpoint=POST /generate-code | error={str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Code generation failed"
        )
