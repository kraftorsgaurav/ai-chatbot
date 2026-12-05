import os
import logging
import asyncio
from dotenv import load_dotenv
from anthropic import Anthropic, APIError, RateLimitError, APITimeoutError
from anthropic import AsyncAnthropic

load_dotenv()

logger = logging.getLogger(__name__)

# =====================================================
# 🔐 ENV CONFIG
# =====================================================

CLAUDE_API_KEY = os.getenv("ANTHROPIC_API_KEY")
CLAUDE_MODEL = os.getenv(
    "CLAUDE_MODEL",
    "claude-sonnet-4-5-20250929"
)

if not CLAUDE_API_KEY:
    raise RuntimeError("❌ ANTHROPIC_API_KEY missing in .env")


# =====================================================
# CLAUDE ENGINE (PURE INFRA LAYER)
# =====================================================

class ClaudeClient:
    
    def __init__(self):
        self.client = AsyncAnthropic(api_key=CLAUDE_API_KEY)
        self.model = CLAUDE_MODEL

    async def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.4,
        max_tokens: int = 1024,
        max_retries: int = 3
    ) -> dict:

        for attempt in range(max_retries):
            try:
                response = await self.client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=system_prompt,
                    messages=[
                        {"role": "user", "content": user_prompt}
                    ],
                )
                return {
                    "text": response.content[0].text,
                    "usage": response.usage
                }


            except (RateLimitError, APITimeoutError) as e:
                logger.warning(f"Claude retry {attempt + 1}: {e}")
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(2 ** attempt)

            except APIError as e:
                logger.error(f"Claude API error: {e}")
                raise

            except Exception as e:
                logger.error(f"Unexpected Claude error: {e}")
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(2 ** attempt)

    # =========================
    # 🌐 WEB SEARCH (TOOLS)
    # =========================
    async def web_search(
        self,
        query: str,
        max_results: int = 3,
        max_tokens: int = 400,
        max_retries: int = 2
    ):
        for attempt in range(max_retries):
            try:
                response = await self.client.messages.create(
                    model=self.model,
                    max_tokens=max_tokens,
                    messages=[
                        {
                            "role": "user",
                            "content": f"""
                                Find the top {max_results} most relevant web results for:
                                "{query}"

                                For each result include:
                                - title
                                - url
                                - short snippet (1–2 lines)
                            """
                        }
                    ],
                    tools=[{
                        "type": "web_search_20250305",
                        "name": "web_search",
                        "max_uses": 1
                    }]
                )
                return response

            except (RateLimitError, APITimeoutError) as e:
                logger.warning(f"Claude web search retry {attempt + 1}: {e}")
                if attempt == max_retries - 1:
                    raise
                await asyncio.sleep(2 ** attempt)

            except APIError as e:
                logger.error(f"Claude web search API error: {e}")
                raise

# =====================================================
# ✅ SINGLETON
# =====================================================

claude_client = ClaudeClient()