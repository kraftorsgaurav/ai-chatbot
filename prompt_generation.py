import os
import re
import logging
import asyncio
import json
import time
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from logging_config import get_logger, set_session_id, log_request, log_response
from pydantic import BaseModel, Field, field_validator
from typing import Optional, Literal, List, Dict
from uuid import uuid4
from datetime import datetime
from dotenv import load_dotenv

# Import existing AI clients
from claude_engine import claude_client
from gemini_engine import gemini_client
from openai import AsyncOpenAI

from file_rag import process_uploaded_file as file_rag_process_upload, get_context_for_query as file_rag_get_context, build_query_with_attachment
from ai_utils import pick_first_valid_response

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = get_logger("Prompt Generation")

# Check if Gemini is enabled
ENABLE_GEMINI = os.getenv("ENABLE_GEMINI", "false").lower() == "true"

# Initialize OpenAI client
openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Initialize FastAPI
app = FastAPI(
    title="EVA Prompt Generator",
    description="AI-powered prompt generator similar to Prompt Cowboy",
    version="1.0.0"
)

# =====================================================
# DATA MODELS
# =====================================================

class PromptGenerationRequest(BaseModel):
    query: str
    session_id: Optional[str] = Field(default_factory=lambda: str(uuid4()))
    provider: Optional[Literal["gpt", "claude", "gemini"]] = None  # None = auto-race mode
    instant_thinking: Optional[bool] = False
    deep_research: Optional[bool] = False

    @field_validator("provider", mode="before")
    def validate_provider(cls, v):
        if v is None or str(v).strip() == "":
            return None  # Auto-race mode
        if v not in ["gpt", "claude", "gemini"]:
            raise ValueError("provider must be gpt / claude / gemini or None for auto-race")
        return v

class StandardResponseModel(BaseModel):
    success: bool
    message: str
    content: Dict
    updated_history: list
    session_id: str

# Session storage
session_data: Dict[str, Dict] = {}

ATTACHMENT_TEMP_DIR = "temp_files"
os.makedirs(ATTACHMENT_TEMP_DIR, exist_ok=True)

# =====================================================
# GREETING DETECTION (LLM-generated response for hi/hello)
# =====================================================
PROMPT_GREETING_FALLBACK = (
    "Hello! I'm here to help you create effective prompts. Describe what you'd like to achieve or paste your draft, and I'll structure it for you!"
)

_GREETING_SYSTEM = "You are a friendly assistant. The user just said a greeting (e.g. hi, hello, hey). Reply in 1-2 short sentences: greet them back and briefly say what you can help with. Be warm and concise. No lists, no code, no markdown."

_GREETING_DETECT_PROMPT = "You are a classifier. Does the following user message contain ONLY a greeting or small talk (e.g. hi, hello, hey, good morning, how are you) with no specific question, request, or task? Reply with exactly one word: YES or NO."


async def _is_greeting_llm_async(text: str) -> bool:
    """Use LLM to detect if message is only a greeting. Falls back to rule-based _is_greeting on failure."""
    if not text or not text.strip():
        return False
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
    """Ask LLM for a short greeting reply. Falls back to static message on failure."""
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
        return text if text else PROMPT_GREETING_FALLBACK
    except Exception:
        return PROMPT_GREETING_FALLBACK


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


# =====================================================
# PROMPT TEMPLATES
# =====================================================

GREAT_PROMPT_SYSTEM = """You are an expert prompt engineer specializing in creating highly structured, effective prompts using the STOK framework (Situation, Task, Objective, Knowledge).

Your task is to transform a user's simple query into a comprehensive, well-structured prompt.

Output Format (JSON):
{
  "situation": "Detailed context and background for the task",
  "task": "Clear, specific action to be performed",
  "objective": "The goal and desired outcome",
  "knowledge": [
    "Key point or constraint 1",
    "Key point or constraint 2",
    "Key point or constraint 3"
  ]
}

Rules:
- Situation: Provide rich context that helps the AI understand the scenario
- Task: Be specific and actionable
- Objective: Clearly state the desired outcome
- Knowledge: Include 3-5 key points covering constraints, best practices, or important details
- Output ONLY valid JSON, nothing else"""



# =====================================================
# AI CLIENT FUNCTIONS
# =====================================================

async def call_gpt(system_prompt: str, user_prompt: str, max_tokens: int = 800) -> str:
    """Call GPT model with retry logic"""
    try:
        response = await openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.7,
            max_tokens=max_tokens
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"GPT error: {e}")
        raise HTTPException(status_code=500, detail=f"GPT service error: {str(e)}")

async def call_claude(system_prompt: str, user_prompt: str, max_tokens: int = 800) -> str:
    """Call Claude model with retry logic"""
    try:
        response = await claude_client.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.7,
            max_tokens=max_tokens
        )
        return response["text"].strip()
    except Exception as e:
        logger.error(f"Claude error: {e}")
        raise HTTPException(status_code=500, detail=f"Claude service error: {str(e)}")

async def call_gemini(system_prompt: str, user_prompt: str, max_tokens: int = 800) -> str:
    """Call Gemini model with retry logic"""
    try:
        response = await gemini_client.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.7,
            max_tokens=max_tokens
        )
        return response.strip()
    except Exception as e:
        logger.error(f"Gemini error: {e}")
        raise HTTPException(status_code=500, detail=f"Gemini service error: {str(e)}")

async def call_ai_model(provider: str, system_prompt: str, user_prompt: str, max_tokens: int = 800) -> str:
    """Route to appropriate AI model"""
    if provider == "gpt":
        return await call_gpt(system_prompt, user_prompt, max_tokens)
    elif provider == "claude":
        return await call_claude(system_prompt, user_prompt, max_tokens)
    elif provider == "gemini":
        return await call_gemini(system_prompt, user_prompt, max_tokens)
    else:
        raise ValueError(f"Unknown provider: {provider}")


# =====================================================
# INSTANT THINKING FUNCTIONS
# =====================================================

INSTANT_THINKING_SYSTEM_PROMPT = """You are in INSTANT THINKING mode for prompt generation. Provide quick, concise prompt structures optimized for speed.

QUERY TYPE DETECTION:
- CASUAL/GREETING: Respond naturally and briefly (1-2 sentences max). NO structure.
- SIMPLE PROMPT REQUEST: Give direct STOK structure quickly (50-100 words total).
- COMPLEX PROMPT REQUEST: Quick analysis (1 sentence) → STOK structure → Key points (100-200 words max).

RULES:
- Prioritize speed over detail
- For casual queries: respond naturally, no structure
- For prompt requests: Provide STOK framework (Situation, Task, Objective, Knowledge) concisely
- Maximum 200 words
- Be conversational and direct
- Output JSON format for structured prompts"""


async def call_gpt_instant_thinking(system_prompt: str, user_prompt: str) -> str:
    """Optimized GPT request for instant thinking"""
    try:
        response = await openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2,
            max_tokens=250
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logger.error(f"GPT instant thinking error: {e}")
        raise HTTPException(status_code=500, detail=f"GPT service error: {str(e)}")


async def call_claude_instant_thinking(system_prompt: str, user_prompt: str) -> str:
    """Optimized Claude request for instant thinking"""
    try:
        response = await claude_client.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.2,
            max_tokens=250
        )
        return response["text"].strip()
    except Exception as e:
        logger.error(f"Claude instant thinking error: {e}")
        raise HTTPException(status_code=500, detail=f"Claude service error: {str(e)}")


async def call_gemini_instant_thinking(system_prompt: str, user_prompt: str) -> str:
    """Optimized Gemini request for instant thinking"""
    try:
        response = await gemini_client.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.2,
            max_tokens=250,
            max_retries=1
        )
        return response.strip()
    except Exception as e:
        logger.error(f"Gemini instant thinking error: {e}")
        raise HTTPException(status_code=500, detail=f"Gemini service error: {str(e)}")


# -------------------------------
# DEEP RESEARCH - Web Search Functions
# -------------------------------
async def deep_research_web_search_prompt(query: str, provider: str = "gpt") -> list:
    """Perform comprehensive web search for deep research"""
    import requests
    import re
    if provider.lower() == "gpt":
        try:
            response = await openai_client.chat.completions.create(
                model="gpt-4o-mini",
                tools=[{"type": "web_search", "external_web_access": True}],
                tool_choice={"type": "web_search"},
                messages=[
                    {"role": "user", "content": f"Find 5-7 authoritative sources for: {query}. Format as: [Title](URL) - insights"}
                ],
                temperature=0.3,
                max_tokens=2048,
            )
            text = response.choices[0].message.content
            pattern = re.compile(r"\[([^\]]+)\]\((https?://[^\)]+)\)")
            matches = list(pattern.finditer(text))
            results = []
            for idx, match in enumerate(matches):
                if len(results) == 7:
                    break
                title = match.group(1).strip()
                link = match.group(2).strip()
                start_pos = match.end()
                end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
                snippet = text[start_pos:end_pos].strip().split(" - ", 1)[-1].strip()
                results.append({"title": title, "link": link, "snippet": snippet, "source": "gpt"})
            return results
        except Exception as e:
            logger.warning(f"GPT deep research search failed: {e}")
            return await deep_research_web_search_prompt(query, provider="google")
    
    if provider.lower() == "google":
        try:
            search_url = "https://www.googleapis.com/customsearch/v1"
            params = {
                "q": query,
                "key": os.getenv("GOOGLE_API_KEY"),
                "cx": os.getenv("GOOGLE_CX"),
                "num": 7
            }
            response = requests.get(search_url, params=params, timeout=10)
            data = response.json()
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


async def deep_research_web_search_prompt(query: str, provider: str = "gpt") -> list:
    """Perform comprehensive web search for deep research"""
    import requests
    import re
    import os
    if provider.lower() == "gpt":
        try:
            response = await openai_client.chat.completions.create(
                model="gpt-4o-mini",
                tools=[{"type": "web_search", "external_web_access": True}],
                tool_choice={"type": "web_search"},
                messages=[
                    {"role": "user", "content": f"Find 5-7 authoritative sources for: {query}. Format as: [Title](URL) - insights"}
                ],
                temperature=0.3,
                max_tokens=2048,
            )
            text = response.choices[0].message.content
            pattern = re.compile(r"\[([^\]]+)\]\((https?://[^\)]+)\)")
            matches = list(pattern.finditer(text))
            results = []
            for idx, match in enumerate(matches):
                if len(results) == 7:
                    break
                title = match.group(1).strip()
                link = match.group(2).strip()
                start_pos = match.end()
                end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
                snippet = text[start_pos:end_pos].strip().split(" - ", 1)[-1].strip()
                results.append({"title": title, "link": link, "snippet": snippet, "source": "gpt"})
            return results
        except Exception as e:
            logger.warning(f"GPT deep research search failed: {e}")
            return await deep_research_web_search_prompt(query, provider="google")
    
    if provider.lower() == "google":
        try:
            search_url = "https://www.googleapis.com/customsearch/v1"
            params = {
                "q": query,
                "key": os.getenv("GOOGLE_API_KEY"),
                "cx": os.getenv("GOOGLE_CX"),
                "num": 7
            }
            response = requests.get(search_url, params=params, timeout=10)
            data = response.json()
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


async def generate_great_prompt_deep_research(query: str, provider: str, search_results: list) -> Dict:
    """Generate prompt with deep research mode - comprehensive with sources"""
    sources_text = ""
    if search_results:
        sources_text = "\n\nRESEARCH SOURCES:\n"
        for idx, result in enumerate(search_results, 1):
            sources_text += f"\n{idx}. [{result.get('title', 'Untitled')}]({result.get('link', '')})\n"
            sources_text += f"   {result.get('snippet', '')}\n"
    
    system_prompt = """You are an EXPERT PROMPT ENGINEER conducting industry-level deep research for prompt generation.

INSTRUCTIONS:
1. SYNTHESIZE: Analyze ALL sources and identify key patterns, trends, and insights
2. INDUSTRY CONTEXT: Provide industry-level analysis, benchmarks, and standards
3. MULTI-PERSPECTIVE: Present different viewpoints from sources
4. DATA-DRIVEN: Include statistics and quantitative insights
5. RECENT TRENDS: Highlight current trends and future implications
6. COMPREHENSIVE: Cover all major aspects
7. CITATIONS: Reference sources when making claims (use source numbers)
8. STRUCTURE: Create comprehensive STOK framework (Situation, Task, Objective, Knowledge) based on research

Output JSON format with STOK framework enriched by research insights."""
    
    user_prompt = f"""
RESEARCH QUERY:
{query}

{sources_text}

Create a comprehensive, industry-level prompt structure (STOK framework) based on the research sources above.
""".strip()
    
    response = await call_ai_model(provider, system_prompt, user_prompt, max_tokens=2000)
    
    try:
        cleaned = response.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {
            "situation": "Context enriched by research",
            "task": query,
            "objective": "Complete the requested task effectively with industry insights",
            "knowledge": ["Based on research sources", "Industry best practices", "Current trends"]
        }


async def generate_great_prompt_instant_thinking(query: str, provider: str) -> Dict:
    """Generate prompt with instant thinking mode - optimized for speed"""
    user_prompt = f"Create a prompt structure for: {query}"
    
    if provider == "gpt":
        response = await call_gpt_instant_thinking(INSTANT_THINKING_SYSTEM_PROMPT, user_prompt)
    elif provider == "claude":
        response = await call_claude_instant_thinking(INSTANT_THINKING_SYSTEM_PROMPT, user_prompt)
    elif provider == "gemini":
        response = await call_gemini_instant_thinking(INSTANT_THINKING_SYSTEM_PROMPT, user_prompt)
    else:
        raise ValueError(f"Unknown provider: {provider}")
    
    # Parse JSON response
    try:
        cleaned = response.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback structure
        return {
            "situation": "Context for the task",
            "task": query,
            "objective": "Complete the requested task effectively",
            "knowledge": ["Follow best practices", "Ensure quality output"]
        }

# =====================================================
# PROMPT GENERATION FUNCTIONS
# =====================================================

async def fetch_prompt_generator(coroutine, provider: str):
    start = time.time()
    try:
        result = await coroutine
        elapsed = time.time() - start
        return provider, result, elapsed
    except Exception as e:
        elapsed = time.time() - start
        return provider, f"Error: {e}", elapsed


async def generate_great_prompt(query: str, provider: str) -> Dict:
    """Generate a structured prompt with STOK framework"""
    
    user_prompt = f"Create a comprehensive prompt for this query:\n\n{query}"
    
    response = await call_ai_model(provider, GREAT_PROMPT_SYSTEM, user_prompt, max_tokens=2500)
    
    # Parse JSON response
    try:
        # Clean response if it has markdown code blocks
        cleaned = response.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse great prompt JSON: {e}\nResponse length: {len(response)}\nResponse preview: {response[:200]}...\nResponse end: ...{response[-200:]}")
        # Fallback structure
        return {
            "situation": "Context for the task",
            "task": query,
            "objective": "Complete the requested task effectively",
            "knowledge": ["Follow best practices", "Ensure quality output", "Meet user requirements"]
        }

# =====================================================
# API ENDPOINTS
# =====================================================

@app.post("/prompt-generator/generate", response_model=StandardResponseModel)
async def generate_prompts(request: PromptGenerationRequest):
    """Generate both lazy and great prompts for a user query"""
    try:
        session_id = request.session_id
        set_session_id(session_id)
        log_request(logger, "POST /prompt-generator/generate", {
            "query": (request.query or "")[:300], "provider": request.provider,
            "deep_research": getattr(request, "deep_research", False),
            "instant_thinking": getattr(request, "instant_thinking", False),
            "session_id": session_id,
        }, session_id)
        provider = request.provider
        
        # Initialize session if needed
        if session_id not in session_data:
            session_data[session_id] = {
                "history": [],
                "query": request.query,
                "provider": provider,
                "last_attachment_file_id": None,
            }
        effective_query = request.query
        if session_data[session_id].get("last_attachment_file_id"):
            try:
                ctx_result = await file_rag_get_context(
                    session_id, session_data[session_id]["last_attachment_file_id"], request.query,
                    openai_client=openai_client, top_k=5
                )
                ctx = (ctx_result.get("context") or "").strip()
                summary = (ctx_result.get("summary") or "").strip()
                effective_query = build_query_with_attachment(request.query, ctx, summary)
            except Exception:
                pass
        # Update session
        session_data[session_id]["history"].append({
            "timestamp": datetime.now().isoformat(),
            "query": request.query,
            "provider": provider or "auto"
        })

        # Greeting: LLM-based detection, then LLM-generated friendly intro
        if await _is_greeting_llm_async(request.query or ""):
            greeting_content = await _get_greeting_response_async(
                "Prompt generator. You help users create effective prompts using the STOK framework (Situation, Task, Objective, Knowledge).",
                request.query or "",
            )
            log_response(logger, "POST /prompt-generator/generate", {"success": True, "greeting": True, "session_id": session_id}, session_id)
            return StandardResponseModel(
                success=True,
                message="Greeting acknowledged",
                content={
                    "user_prompt": request.query,
                    "chatbot_response": greeting_content,
                    "prompt": None,
                },
                updated_history=session_data[session_id]["history"],
                session_id=session_id
            )
        
        # Check for deep research mode
        if request.deep_research:
            logger.info(f"Deep research mode activated for provider: {provider}")
            
            # Perform web search
            search_provider = provider if provider else "gpt"
            search_results = await deep_research_web_search_prompt(request.query, provider=search_provider)
            if not search_results:
                search_results = await deep_research_web_search_prompt(request.query, provider="google")
            
            logger.info(f"Found {len(search_results)} research sources")
            
            # Generate prompt with research context
            if provider is None:
                tasks = [
                    asyncio.create_task(fetch_prompt_generator(generate_great_prompt_deep_research(request.query, "gpt", search_results), "gpt")),
                    asyncio.create_task(fetch_prompt_generator(generate_great_prompt_deep_research(request.query, "claude", search_results), "claude"))
                ]
                if ENABLE_GEMINI:
                    tasks.append(asyncio.create_task(fetch_prompt_generator(generate_great_prompt_deep_research(request.query, "gemini", search_results), "gemini")))
                
                provider_used, great_prompt, elapsed = await pick_first_valid_response(tasks)
                
                if isinstance(great_prompt, str) and great_prompt.startswith("Error:"):
                    raise HTTPException(status_code=500, detail="All AI providers failed for deep research")
                
                provider = provider_used
            else:
                if provider == "gemini" and not ENABLE_GEMINI:
                    logger.warning("Gemini is disabled, falling back to GPT")
                    provider = "gpt"
                great_prompt = await generate_great_prompt_deep_research(request.query, provider, search_results)
            
            content = {
                "user_prompt": request.query,
                "prompt": great_prompt,
                "model_used": provider,
                "mode": "deep_research",
                "sources_count": len(search_results)
            }
            
            log_response(logger, "POST /prompt-generator/generate", {"success": True, "mode": "deep_research", "session_id": session_id}, session_id)
            return StandardResponseModel(
                success=True,
                message="Deep research prompt generated successfully",
                content=content,
                updated_history=session_data[session_id]["history"],
                session_id=session_id
            )
        
        # Check for instant thinking mode
        if request.instant_thinking:
            logger.info(f"Instant thinking mode activated for provider: {provider}")
            
            if provider is None:
                # Race all models
                tasks = [
                    asyncio.create_task(fetch_prompt_generator(generate_great_prompt_instant_thinking(request.query, "gpt"), "gpt")),
                    asyncio.create_task(fetch_prompt_generator(generate_great_prompt_instant_thinking(request.query, "claude"), "claude"))
                ]
                if ENABLE_GEMINI:
                    tasks.append(asyncio.create_task(fetch_prompt_generator(generate_great_prompt_instant_thinking(request.query, "gemini"), "gemini")))
                
                provider_used, great_prompt, elapsed = await pick_first_valid_response(tasks)
                
                if isinstance(great_prompt, str) and great_prompt.startswith("Error:"):
                    raise HTTPException(status_code=500, detail="All AI providers failed for instant thinking")
                
                provider = provider_used
            else:
                if provider == "gemini" and not ENABLE_GEMINI:
                    raise HTTPException(status_code=400, detail="Gemini is currently disabled.")
                great_prompt = await generate_great_prompt_instant_thinking(request.query, provider)
            
            content = {
                "user_prompt": request.query,
                "prompt": great_prompt,
                "model_used": provider,
                "mode": "instant_thinking"
            }
            log_response(logger, "POST /prompt-generator/generate", {"success": True, "mode": "instant_thinking", "session_id": session_id}, session_id)
            return StandardResponseModel(
                success=True,
                message="Instant thinking prompt generated successfully",
                content=content,
                updated_history=session_data[session_id]["history"],
                session_id=session_id
            )
        
        # If no provider specified, race all models and return fastest
        if provider is None:
            logger.info(f"Racing all models for query: {effective_query[:50]}...")
            
            # Build list of enabled models
            tasks = [
                asyncio.create_task(fetch_prompt_generator(generate_great_prompt(effective_query, "gpt"), "gpt")),
                asyncio.create_task(fetch_prompt_generator(generate_great_prompt(effective_query, "claude"), "claude"))
            ]
            
            # Only include Gemini if enabled
            if ENABLE_GEMINI:
                tasks.append(asyncio.create_task(fetch_prompt_generator(generate_great_prompt(effective_query, "gemini"), "gemini")))
            else:
                logger.info("Gemini is disabled, excluding from race")
            
            provider_used, great_prompt, elapsed = await pick_first_valid_response(tasks)
            
            if isinstance(great_prompt, str) and great_prompt.startswith("Error:"):
                raise HTTPException(status_code=500, detail="All AI providers failed for prompt generation")
                
            provider = provider_used
            logger.info(f"Fastest valid response from: {provider} in {elapsed:.3f}s")
        else:
            # Check if requesting Gemini when it's disabled
            if provider == "gemini" and not ENABLE_GEMINI:
                raise HTTPException(
                    status_code=400, 
                    detail="Gemini is currently disabled. Please use 'gpt' or 'claude' instead."
                )
            
            logger.info(f"Generating prompts for query: {effective_query[:50]}... using {provider}")
            great_prompt = await generate_great_prompt(effective_query, provider)
        
        # Build response content with renamed fields
        content = {
            "user_prompt": request.query,  # Original user query
            "prompt": great_prompt,  # The optimized great prompt
            "model_used": provider
        }
        log_response(logger, "POST /prompt-generator/generate", {"success": True, "session_id": session_id}, session_id)
        return StandardResponseModel(
            success=True,
            message="Prompts generated successfully",
            content=content,
            updated_history=session_data[session_id]["history"],
            session_id=session_id
        )
        
    except Exception as e:
        logger.error(f"Error generating prompts: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/prompt-generator/query-with-attachment", response_model=StandardResponseModel)
async def generate_prompts_with_attachment(
    query: str = Form(...),
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(None),
    provider: Optional[str] = Form(None),
):
    """Generate prompts with uploaded file (PDF, image, DOCX, TXT). Uses file_rag for context."""
    try:
        if not file.filename or not file.filename.strip():
            raise HTTPException(status_code=400, detail="File is required")
        sid = session_id if session_id and str(session_id).strip() else str(uuid4())
        set_session_id(sid)
        log_request(logger, "POST /prompt-generator/query-with-attachment", {"query": (query or "")[:200], "filename": file.filename, "provider": provider, "session_id": sid}, sid)
        if sid not in session_data:
            session_data[sid] = {
                "history": [],
                "query": query,
                "provider": provider,
                "last_attachment_file_id": None,
            }
        session_data[sid]["history"].append({
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "provider": provider or "auto",
        })

        file_id = str(uuid4())
        ext = os.path.splitext(file.filename)[1] or ""
        save_path = os.path.join(ATTACHMENT_TEMP_DIR, f"{file_id}{ext}")
        with open(save_path, "wb") as f:
            f.write(await file.read())
        try:
            await file_rag_process_upload(
                save_path, file.filename, content_type=file.content_type,
                session_id=sid, file_id=file_id, openai_client=openai_client,
            )
            ctx_result = await file_rag_get_context(
                sid, file_id, query, openai_client=openai_client, top_k=5,
            )
            context = (ctx_result.get("context") or "").strip()
            summary = (ctx_result.get("summary") or "").strip()
        finally:
            if os.path.isfile(save_path):
                try:
                    os.remove(save_path)
                except Exception:
                    pass
        session_data[sid]["last_attachment_file_id"] = file_id
        effective_query = build_query_with_attachment(query, context, summary)

        if provider and str(provider).strip() and provider in ("gpt", "claude", "gemini"):
            if provider == "gemini" and not ENABLE_GEMINI:
                raise HTTPException(status_code=400, detail="Gemini is currently disabled.")
            great_prompt = await generate_great_prompt(effective_query, provider)
        else:
            tasks = [
                asyncio.create_task(fetch_prompt_generator(generate_great_prompt(effective_query, "gpt"), "gpt")),
                asyncio.create_task(fetch_prompt_generator(generate_great_prompt(effective_query, "claude"), "claude"))
            ]
            if ENABLE_GEMINI:
                tasks.append(asyncio.create_task(fetch_prompt_generator(generate_great_prompt(effective_query, "gemini"), "gemini")))
            
            provider_used, great_prompt, elapsed = await pick_first_valid_response(tasks)
            
            if isinstance(great_prompt, str) and great_prompt.startswith("Error:"):
                raise HTTPException(status_code=500, detail="All AI providers failed for attachment prompt generation")
            
            provider = provider_used

        content = {
            "user_prompt": query,
            "prompt": great_prompt,
            "model_used": provider,
            "mode": "attachment",
        }
        log_response(logger, "POST /prompt-generator/query-with-attachment", {"success": True, "session_id": sid}, sid)
        return StandardResponseModel(
            success=True,
            message="Prompt generated from attached document",
            content=content,
            updated_history=session_data[sid]["history"],
            session_id=sid,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[OUTPUT] endpoint=POST /prompt-generator/query-with-attachment | error={str(e)}")
        raise HTTPException(status_code=500, detail="Attachment prompt generation failed")


@app.get("/prompt-generator/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "Prompt Generator",
        "models_available": ["gpt", "claude", "gemini"]
    }