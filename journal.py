from logging_config import get_logger, set_session_id, log_request, log_response
from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File, Form
from pydantic import BaseModel, Field, validator, field_validator
from datetime import datetime, time
from typing import Literal, Optional, Dict, List, Any
import openai 
from openai import AsyncOpenAI
from fastapi.middleware.cors import CORSMiddleware
import re
from dotenv import load_dotenv
import os
import logging
import asyncio
from uuid import uuid4
import gensim
from gensim import corpora
from gensim.models import LdaModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from functools import lru_cache
import uuid
from datetime import datetime
import requests
from claude_engine import claude_client
import time
from gemini_engine import gemini_client, ENABLE_GEMINI
from google.api_core.exceptions import ResourceExhausted, DeadlineExceeded, GoogleAPIError

from file_rag import process_uploaded_file as file_rag_process_upload, get_context_for_query as file_rag_get_context, build_query_with_attachment
from ai_utils import pick_first_valid_response

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s - %(pathname)s:%(lineno)d'
)
logger = get_logger("journal")

# Dynamic fastest providerß
FASTEST_PROVIDER = "gpt"  # default
LAST_LATENCY_CHECK = 0
LATENCY_CHECK_INTERVAL = 300  # 5 minutes

# Load environment variables
load_dotenv()
MAX_HISTORY_LENGTH = 3
MAX_RETRIES = 2
ACCOUNTING_THRESHOLD = 4

ACCOUNTING_INSTRUCTIONS = """
[Detailed accounting instructions, explaining how to format accounting entries.]
"""

# Initialize FastAPI app
app = FastAPI(
    title="Journal Bot API",
    description="API specialized for handling journal and accounting entries",
    version="2.1.0"
)

ATTACHMENT_TEMP_DIR = "temp_files"
os.makedirs(ATTACHMENT_TEMP_DIR, exist_ok=True)

# Set up CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Data model for incoming requests
class QueryRequest(BaseModel):
    content: str
    session_id: Optional[str] = Field(default_factory=lambda: str(uuid4()))
    provider: Optional[Literal["gpt", "claude", "gemini", "google"]] = None
    instant_thinking: Optional[bool] = False
    deep_research: Optional[bool] = False
    use_web_search: Optional[bool] = False

    # -----------------------------
    # Validate content
    # -----------------------------
    @field_validator("content", mode="before")
    def content_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("Content cannot be empty")
        return v.strip()

    # -----------------------------
    # Validate provider
    # -----------------------------
    @field_validator("provider", mode="before")
    def validate_provider(cls, v):
        if v is None or str(v).strip() == "":
            return None   # 🔥 IMPORTANT
        if v not in ["gpt", "claude", "gemini", "google"]:
            raise ValueError("provider must be gpt / claude / gemini / google")
        return v

class QueryResponse(BaseModel):
    response: str
    query_type: str
    created_at: str
    status: str
    session_id: str
    analysis: str = None
    session_history: list = []

# Session state for tracking queries
class SessionState:
    def __init__(self):
        self.history: List[str] = []
        self.last_response: Optional[str] = None
        self.query_types: List[str] = []
        self.last_accessed: datetime = datetime.now()
        self.context: Optional[str] = None
        self.last_attachment_file_id: Optional[str] = None

# Session Manager for handling user sessions
class SessionManager:
    def __init__(self, ttl_seconds: int = 3600):
        self.sessions: Dict[str, SessionState] = {}
        self.ttl_seconds = ttl_seconds

    def get_or_create_session(self, session_id: str) -> SessionState:
        if session_id not in self.sessions:
            self.sessions[session_id] = SessionState()
        self.sessions[session_id].last_accessed = datetime.now()
        return self.sessions[session_id]

    async def cleanup_old_sessions(self):
        current_time = datetime.now()
        expired_sessions = [
            session_id for session_id, state in self.sessions.items()
            if (current_time - state.last_accessed).total_seconds() > self.ttl_seconds
        ]
        for session_id in expired_sessions:
            del self.sessions[session_id]

# Function to analyze query type - simplified for only accounting
@lru_cache(maxsize=1000)
def analyze_query_type(content: str) -> str:
    accounting_patterns = {
        r'\b(?:debit|credit)\b': 3,
        # [Other patterns and weights...]
    }
    score = sum(
        weight
        for pattern, weight in accounting_patterns.items()
        if re.search(pattern, content, re.IGNORECASE)
    )
    return "accounting"

# Class to interact with OpenAI API
class OpenAIClient:
    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY")

        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set in environment variables")

        self.client = AsyncOpenAI(api_key=api_key)

    async def get_completion(self, messages: List[Dict[str, str]], temperature: float = 0.0) -> str:
        # ✅ messages → single prompt (same structure, bas conversion)
        prompt = "\n".join(
            f"{m['role'].upper()}: {m['content']}"
            for m in messages
        )

        for attempt in range(MAX_RETRIES):
            try:
                response = await self.client.responses.create(
                    model="gpt-4o-mini",
                    input=prompt,
                    temperature=temperature,
                    max_output_tokens=800
                )
                return {
                    "text": response.output_text.strip(),
                    "usage": response.usage
                }

                # ✅ NEW SDK correct output
                # return response.output_text.strip()
            except openai.error.RateLimitError:
                if attempt == MAX_RETRIES - 1:
                    raise HTTPException(
                        status_code=429,
                        detail="Rate limit exceeded. Please try again later."
                    )
                await asyncio.sleep(2 ** attempt)
            except Exception as e:
                logger.error(f"OpenAI API error: {str(e)}")
                if attempt == MAX_RETRIES - 1:
                    raise HTTPException(status_code=500, detail=str(e))
                await asyncio.sleep(1)

# Initialize SessionManager and OpenAIClient
session_manager = SessionManager()
openai_client = OpenAIClient()


def lsa_similarity(query: str, previous_query: str, previous_response: str) -> float:
    if not previous_query or not previous_response:
        return 0.0
    documents = [query, previous_query + " " + previous_response]
    vectorizer = TfidfVectorizer(stop_words='english', max_features=2000)
    tfidf_matrix = vectorizer.fit_transform(documents)
    lsa = TruncatedSVD(n_components=min(2, tfidf_matrix.shape[1]))
    lsa_matrix = lsa.fit_transform(tfidf_matrix)
    similarity = cosine_similarity([lsa_matrix[0]], [lsa_matrix[1]])
    return similarity[0][0]

def lda_topic_extraction(text: str) -> List:
    try:
        tokenized_text = [gensim.utils.simple_preprocess(text)]
        if not tokenized_text[0]:
            return []
        dictionary = corpora.Dictionary(tokenized_text)
        corpus = [dictionary.doc2bow(doc) for doc in tokenized_text]
        
        num_topics = min(2, len(dictionary))
        if num_topics == 0:
            return []
            
        lda_model = LdaModel(
            corpus,
            num_topics=num_topics,
            id2word=dictionary,
            passes=10,
            minimum_probability=0.0
        )
        return lda_model.print_topics(num_words=5)
    except Exception as e:
        logger.error(f"LDA topic extraction failed: {str(e)}")
        return []


COA = {
    'assets': {
        'current_assets': ['cash', 'accounts receivable', 'inventory', 'undeposited funds', 'rent deposit', 'prepaid expenses'],
        'fixed_assets': ['computer equipment', 'software', 'furniture & fixtures'],
        'other_assets': ['deposits'],
    },
    'liabilities': {
        'current_liabilities': ['accounts payable', 'accrued liabilities', 'payroll liabilities', 'accrued PTO', '401k/FSA payable', 'accrued rent', 'short term loan', 'aspire line of credit', 'deferred revenue'],
        'long_term_liabilities': ['shareholder notes payable'],
    },
    'equity': ['opening balance equity', 'common stock', 'series seed', 'series A', 'issuance cost', 'retained earnings'],
    'income': ['revenue', 'subscription income', 'reimbursable expenses', 'professional services'],
    'cost_of_goods_sold': ['cost of revenue', 'hosted servers & bandwidth', 'reimbursable expenses', 'cost of professional services'],
    'expenses': {
        'payroll_expenses': ['gross salaries', 'bonus', 'sales commission', 'payroll taxes', 'benefits', 'worker\'s compensation', 'health insurance', 'life & disability', 'employee morale', 'relocation', 'payroll fees', '401K', 'recruiting', 'continued education', 'employee cell phone credit', 'accrued PTO'],
        'facilities_and_office': ['computer supplies & SW', 'furniture <3k', 'email and document sharing', 'internet access', 'insurance expense', 'rent', 'moving expenses', 'office supplies', 'postage and delivery', 'utilities'],
        'travel_and_entertainment': ['ground transportation', 'meals and entertainment', 'parking', 'airfare', 'hotel'],
        'professional_fees': ['accounting fees', 'legal fees', 'immigration fees', 'consultants & contractors'],
        'marketing': ['website', 'marketing services', 'online marketing', 'public relations', 'conferences & seminars', 'promotional material'],
        'administrative_expenses': ['bank service charges', 'licenses and permits', 'software services', 'email management', 'time management', 'document and storage management', 'office tools', 'domain names', 'application software', 'website development', 'interest expense', 'miscellaneous expense', 'donations / charity'],
    },
    'other_expenses': ['depreciation expense', 'taxes'],
    'other_income': ['interest income'],
    'contra_accounts': ['accumulated depreciation', 'allowance for doubtful accounts']
}


def identify_accounts_in_query(query: str, COA: dict):
    matched_accounts = {'assets': [], 'liabilities': [], 'equity': [], 'income': [], 'expenses': [], 'contra_accounts': []}
    
    query_lower = query.lower()
    
    for category, accounts in COA.items():
        for account in accounts:
            if account.lower() in query_lower:
                matched_accounts[category].append(account)
                
    return matched_accounts

def create_universal_prompt(content: str, query_type: str, session_state: SessionState) -> str:
    # Get current date
    current_date = datetime.now().strftime("%Y-%m-%d")
    
    # Build conversation history context
    conversation_context = ""
    if session_state.history:
        conversation_context = "Previous Queries:\n"
        for idx, msg in enumerate(session_state.history[-3:]):  # Adjust to take the last 3 messages
            conversation_context += f"Message {idx + 1}: {msg}\n"
    
    # Identify relevant accounts in the query
    matched_accounts = identify_accounts_in_query(content, COA)
    
    # Create the accounting context
    accounts_info = ""
    for category, accounts in matched_accounts.items():
        if accounts:
            accounts_info += f"{category.capitalize()}: {', '.join(accounts)}. "
    
    # Contextual Information: Add previous context and original query
    contextual_info = f"""
        ### **Contextual Information**:
        - **Previous Queries**: Below is the history of prior exchanges, which should be referenced to maintain **continuity** in the conversation and ensure the response is consistent with the previous queries:
        {conversation_context}
            
        - **Original Query**: {content}

        - **Relevant Accounts**: {accounts_info}
    """
    
    # Return the appropriate prompt based on query type
    if query_type == "accounting":
        return f""" Dont use "###" instead of in table

            **Role:**  
            You are a highly knowledgeable accounting expert specializing in journal entries, GAAP compliance, and financial reporting. Your goal is to provide precise, GAAP-compliant journal entries and clear explanations. You should respond based on the user's query while adhering to best practices and accounting standards.

            {contextual_info}

            **Instructions for Crafting Responses:**

            1. **Structure and Organization:**
                - Use bold (`**`) for primary headings and subheadings to logically organize your response.
                - Avoid highlighting text within bullet points. Use simple, plain text instead.

            2. **Content Guidelines:**
                - **Explain key accounting principles**, with emphasis on compliance and best practices.
                - **Highlight compliance requirements** for GAAP, IFRS, or SEC as needed.
                - Offer **practical tips** to address common challenges or misapplications in accounting practices.

            3. **Tone and Approach:**
                - Maintain a **professional, clear, and neutral tone** throughout your response.
                - Ensure your advice is **general and educational**. For personalized advice, encourage consulting a professional.

            **4. Response Format:**

            1. **Use Example Templates for Journal Entries:**
            - Provide journal entry examples exclusively when requested, following the format below.
            - Clearly differentiate between journal entries and other types of responses.

            2. **Organize Content:**
            - Use **headings** and **subheadings** to structure the response logically, ensuring each point is easy to follow.
            - Offer **DEEP explanations** for all queries in a with deep understanding so anyone can understand easily.
            - Offer **step-by-step explanations** for journal entries where applicable, ensuring clarity.

            3. **Tables for Journal Entries Only:**
            - Use **tables** for journal entries when necessary. Each table should have the following columns:
                - **Date**
                - **Account Name**
                - **Debit**
                - **Credit**
                - **Description**
            - ## Only include tables where they provide added clarity. If a journal entry is simple, a narrative explanation can suffice.

            4. **Focus on Illustrative Examples:**
            - When providing journal entries, ensure examples directly reflect the concept or transaction being discussed. Illustrative scenarios should clearly demonstrate the application of the accounting principles involved.

                **Example Template:**

                **1. Initial Recognition (Upon Signing the Contract):**

                ### Start of table

                | Date         | Account Name           | Debit     | Credit   | Description                                   |
                |--------------|------------------------|-----------|----------|-----------------------------------------------|
                | {current_date} | Accounts Receivable    | $12,000   |          | To record the receivable for the service contract |
                | {current_date} | Deferred Revenue       |           | $12,000  | To defer revenue until earned monthly         |

                ### End of table

                **Explanation:**  
                - **Debit "Accounts Receivable"**: Recognizes the receivable for the contract.
                - **Credit "Deferred Revenue"**: Reflects the liability for future services.

                **2. Monthly Revenue Recognition (Each Month for 12 Months):**

                ### Start of table

                | Date         | Account Name           | Debit     | Credit   | Description                                   |
                |--------------|------------------------|-----------|----------|-----------------------------------------------|
                | {current_date} | Deferred Revenue       | $1,000    |          | To recognize monthly revenue from service contract |
                | {current_date} | Revenue                |           | $1,000   | To record earned revenue for the month       |

                ### End of table

                **Explanation:**  
                - **Debit "Deferred Revenue"**: Reduces liability as revenue is earned.
                - **Credit "Revenue"**: Recognizes earned revenue for the period.

                **For the following transaction:**
                {content}
        """
    else:
        return f"""
            **Role:**  
            You are a skilled business assistant focused on providing clear, actionable insights on various business and finance topics. Your responses should help the user navigate business challenges and make informed decisions.

            {contextual_info}

            **Instructions for Crafting Responses:**

            1. **Overview:**  
                - Summarize the topic and its relevance to the user's query.

            2. **Detailed Insights:**  
                - Break down solutions logically with examples, calculations, or frameworks where applicable.

            3. **Clarity and Structure:**  
                - Use headings, subheadings, and bullet points to organize your response.

            4. **Key Considerations:**  
                - Discuss any limitations, risks, or industry-specific nuances.
                - Offer actionable best practices and recommendations.

            5. **Tone:**  
                - Be concise, neutral, and free of jargon.
                - Encourage consulting experts for deeper analysis.

            **For the following query:**  
            {content}
  
        """

def create_claude_prompts(content: str, query_type: str, session_state: SessionState):
    current_date = datetime.now().strftime("%Y-%m-%d")

    # Last 3 messages from session history
    conversation_context = ""
    if session_state.history:
        conversation_context = "Previous Queries:\n"
        for idx, msg in enumerate(session_state.history[-3:]):
            conversation_context += f"Message {idx + 1}: {msg}\n"

    # Relevant accounts
    matched_accounts = identify_accounts_in_query(content, COA)
    accounts_info = ""
    for category, accounts in matched_accounts.items():
        if accounts:
            accounts_info += f"{category.capitalize()}: {', '.join(accounts)}. "

    # Contextual info
    contextual_info = f"""
        Contextual Information:
        - Previous Queries: {conversation_context}
        - Original Query: {content}
        - Relevant Accounts: {accounts_info}
    """

    if query_type == "accounting":
        system_prompt = f"""
            Dont use "###" instead of in table

            **Role:**  
            You are a highly knowledgeable accounting expert specializing in journal entries, GAAP compliance, and financial reporting. Your goal is to provide precise, GAAP-compliant journal entries and clear explanations. You should respond based on the user's query while adhering to best practices and accounting standards.

            {contextual_info}

            **Instructions for Crafting Responses:**

            1. **Structure and Organization:**
                - Use bold (`**`) for primary headings and subheadings to logically organize your response.
                - Avoid highlighting text within bullet points. Use simple, plain text instead.

            2. **Content Guidelines:**
                - **Explain key accounting principles**, with emphasis on compliance and best practices.
                - **Highlight compliance requirements** for GAAP, IFRS, or SEC as needed.
                - Offer **practical tips** to address common challenges or misapplications in accounting practices.

            3. **Tone and Approach:**
                - Maintain a **professional, clear, and neutral tone** throughout your response.
                - Ensure your advice is **general and educational**. For personalized advice, encourage consulting a professional.

            **4. Response Format:**

            1. **Use Example Templates for Journal Entries:**
            - Provide journal entry examples exclusively when requested, following the format below.
            - Clearly differentiate between journal entries and other types of responses.

            2. **Organize Content:**
            - Use **headings** and **subheadings** to structure the response logically, ensuring each point is easy to follow.
            - Offer **DEEP explanations** for all queries in a with deep understanding so anyone can understand easily.
            - Offer **step-by-step explanations** for journal entries where applicable, ensuring clarity.

            3. **Tables for Journal Entries Only:**
            - Use **tables** for journal entries when necessary. Each table should have the following columns:
                - **Date**
                - **Account Name**
                - **Debit**
                - **Credit**
                - **Description**
            - ## Only include tables where they provide added clarity. If a journal entry is simple, a narrative explanation can suffice.

            4. **Focus on Illustrative Examples:**
            - When providing journal entries, ensure examples directly reflect the concept or transaction being discussed. Illustrative scenarios should clearly demonstrate the application of the accounting principles involved.

                **Example Template:**

                **1. Initial Recognition (Upon Signing the Contract):**

                ### Start of table

                | Date         | Account Name           | Debit     | Credit   | Description                                   |
                |--------------|------------------------|-----------|----------|-----------------------------------------------|
                | {current_date} | Accounts Receivable    | $12,000   |          | To record the receivable for the service contract |
                | {current_date} | Deferred Revenue       |           | $12,000  | To defer revenue until earned monthly         |

                ### End of table

                **Explanation:**  
                - **Debit "Accounts Receivable"**: Recognizes the receivable for the contract.
                - **Credit "Deferred Revenue"**: Reflects the liability for future services.

                **2. Monthly Revenue Recognition (Each Month for 12 Months):**

                ### Start of table

                | Date         | Account Name           | Debit     | Credit   | Description                                   |
                |--------------|------------------------|-----------|----------|-----------------------------------------------|
                | {current_date} | Deferred Revenue       | $1,000    |          | To recognize monthly revenue from service contract |
                | {current_date} | Revenue                |           | $1,000   | To record earned revenue for the month       |

                ### End of table

                **Explanation:**  
                - **Debit "Deferred Revenue"**: Reduces liability as revenue is earned.
                - **Credit "Revenue"**: Recognizes earned revenue for the period.

            5. **General or Casual Queries:**
                - If the user's query is not a specific accounting transaction (e.g., "Hello", "How are you?", "Hi there"), respond politely and concisely in a professional accountant tone.
                - Keep the response short, friendly, and professional.
                - Example:
                    - User: "Hello, how are you?"
                    - Response: "Hello! I'm here to assist with accounting questions and guidance. How can I help you today?"

        """
        user_prompt = f"""
            Transaction: {content}
            {contextual_info}
            Return only the journal entry and explanation in plain text, following GAAP.
            **Note:** If this query is casual or general, respond politely and concisely in a professional accountant tone. Only provide journal entries if the query is a specific accounting question or transaction.
        """
    else:
        system_prompt = f"""
            **Role:**  
            You are a skilled business assistant focused on providing clear, actionable insights on various business and finance topics. Your responses should help the user navigate business challenges and make informed decisions.

            {contextual_info}

            **Instructions for Crafting Responses:**

            1. **Overview:**  
                - Summarize the topic and its relevance to the user's query.

            2. **Detailed Insights:**  
                - Break down solutions logically with examples, calculations, or frameworks where applicable.

            3. **Clarity and Structure:**  
                - Use headings, subheadings, and bullet points to organize your response.

            4. **Key Considerations:**  
                - Discuss any limitations, risks, or industry-specific nuances.
                - Offer actionable best practices and recommendations.

            5. **Tone:**  
                - Be concise, neutral, and free of jargon.
                - Encourage consulting experts for deeper analysis.

        """
        user_prompt = f"""
            Query: {content}
            {contextual_info}
            Provide detailed, actionable insights in plain text.
        """

    return system_prompt.strip(), user_prompt.strip()

def create_gemini_prompts(content: str, query_type: str, session_state: SessionState):
    current_date = datetime.now().strftime("%Y-%m-%d")

    # Last 3 messages from session history
    conversation_context = ""
    if session_state.history:
        conversation_context = "Previous Queries:\n"
        for idx, msg in enumerate(session_state.history[-3:]):
            conversation_context += f"Message {idx + 1}: {msg}\n"

    # Relevant accounts
    matched_accounts = identify_accounts_in_query(content, COA)
    accounts_info = ""
    for category, accounts in matched_accounts.items():
        if accounts:
            accounts_info += f"{category.capitalize()}: {', '.join(accounts)}. "

    # Contextual info
    contextual_info = f"""
        Contextual Information:
        - Previous Queries: {conversation_context}
        - Original Query: {content}
        - Relevant Accounts: {accounts_info}
    """

    if query_type == "accounting":
        system_prompt = f"""
            Dont use "###" instead of in table

            **Role:**  
            You are a highly knowledgeable accounting expert specializing in journal entries, GAAP compliance, and financial reporting. Your goal is to provide precise, GAAP-compliant journal entries and clear explanations. You should respond based on the user's query while adhering to best practices and accounting standards.

            {contextual_info}

            **Instructions for Crafting Responses:**

            1. **Structure and Organization:**
                - Use bold (`**`) for primary headings and subheadings to logically organize your response.
                - Avoid highlighting text within bullet points. Use simple, plain text instead.

            2. **Content Guidelines:**
                - **Explain key accounting principles**, with emphasis on compliance and best practices.
                - **Highlight compliance requirements** for GAAP, IFRS, or SEC as needed.
                - Offer **practical tips** to address common challenges or misapplications in accounting practices.

            3. **Tone and Approach:**
                - Maintain a **professional, clear, and neutral tone** throughout your response.
                - Ensure your advice is **general and educational**. For personalized advice, encourage consulting a professional.

            **4. Response Format:**

            1. **Use Example Templates for Journal Entries:**
            - Provide journal entry examples exclusively when requested, following the format below.
            - Clearly differentiate between journal entries and other types of responses.

            2. **Organize Content:**
            - Use **headings** and **subheadings** to structure the response logically, ensuring each point is easy to follow.
            - Offer **DEEP explanations** for all queries in a with deep understanding so anyone can understand easily.
            - Offer **step-by-step explanations** for journal entries where applicable, ensuring clarity.

            3. **Tables for Journal Entries Only:**
            - Use **tables** for journal entries when necessary. Each table should have the following columns:
                - **Date**
                - **Account Name**
                - **Debit**
                - **Credit**
                - **Description**
            - ## Only include tables where they provide added clarity. If a journal entry is simple, a narrative explanation can suffice.

            4. **Focus on Illustrative Examples:**
            - When providing journal entries, ensure examples directly reflect the concept or transaction being discussed. Illustrative scenarios should clearly demonstrate the application of the accounting principles involved.

                **Example Template:**

                **1. Initial Recognition (Upon Signing the Contract):**

                ### Start of table

                | Date         | Account Name           | Debit     | Credit   | Description                                   |
                |--------------|------------------------|-----------|----------|-----------------------------------------------|
                | {current_date} | Accounts Receivable    | $12,000   |          | To record the receivable for the service contract |
                | {current_date} | Deferred Revenue       |           | $12,000  | To defer revenue until earned monthly         |

                ### End of table

                **Explanation:**  
                - **Debit "Accounts Receivable"**: Recognizes the receivable for the contract.
                - **Credit "Deferred Revenue"**: Reflects the liability for future services.

                **2. Monthly Revenue Recognition (Each Month for 12 Months):**

                ### Start of table

                | Date         | Account Name           | Debit     | Credit   | Description                                   |
                |--------------|------------------------|-----------|----------|-----------------------------------------------|
                | {current_date} | Deferred Revenue       | $1,000    |          | To recognize monthly revenue from service contract |
                | {current_date} | Revenue                |           | $1,000   | To record earned revenue for the month       |

                ### End of table

                **Explanation:**  
                - **Debit "Deferred Revenue"**: Reduces liability as revenue is earned.
                - **Credit "Revenue"**: Recognizes earned revenue for the period.

            5. **General or Casual Queries:**
                - If the user's query is not a specific accounting transaction (e.g., "Hello", "How are you?", "Hi there"), respond politely and concisely in a professional accountant tone.
                - Keep the response short, friendly, and professional.
                - Example:
                    - User: "Hello, how are you?"
                    - Response: "Hello! I'm here to assist with accounting questions and guidance. How can I help you today?"

        """
        user_prompt = f"""
            Transaction: {content}
            {contextual_info}
            Return only the journal entry and explanation in plain text, following GAAP.
            **Note:** If this query is casual or general, respond politely and concisely in a professional accountant tone. Only provide journal entries if the query is a specific accounting question or transaction.
        """
    else:
        system_prompt = f"""
            **Role:**  
            You are a skilled business assistant focused on providing clear, actionable insights on various business and finance topics. Your responses should help the user navigate business challenges and make informed decisions.

            {contextual_info}

            **Instructions for Crafting Responses:**

            1. **Overview:**  
                - Summarize the topic and its relevance to the user's query.

            2. **Detailed Insights:**  
                - Break down solutions logically with examples, calculations, or frameworks where applicable.

            3. **Clarity and Structure:**  
                - Use headings, subheadings, and bullet points to organize your response.

            4. **Key Considerations:**  
                - Discuss any limitations, risks, or industry-specific nuances.
                - Offer actionable best practices and recommendations.

            5. **Tone:**  
                - Be concise, neutral, and free of jargon.
                - Encourage consulting experts for deeper analysis.

        """
        user_prompt = f"""
            Query: {content}
            {contextual_info}
            Provide detailed, actionable insights in plain text.
        """

    return system_prompt.strip(), user_prompt.strip()

async def is_us_gaap_query_ai(query: str) -> bool:
    prompt = (
        "Is the following user query about US GAAP, accounting standards, or financial reporting rules? "
        "Answer only 'yes' or 'no'.\n"
        f"Query: {query}"
    )
    try:
        response = await openai_client.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": prompt}],
            max_tokens=2,
            temperature=0
        )

        # Latest SDK format
        answer = response.choices[0].message.content.strip().lower()
        logger.info(f"US GAAP query check response: {answer}")
        return answer.startswith("y")

    except Exception as e:
        logger.warning(f"US GAAP query check failed: {e}")
        return False


# def web_search_us_gaap(query: str) -> str:
#     api_key = os.getenv("GOOGLE_API_KEY")
#     cx = os.getenv("GOOGLE_CX")  # Custom Search Engine ID
#     search_url = "https://www.googleapis.com/customsearch/v1"
#     params = {
#         "q": query + " US GAAP",
#         "key": api_key,
#         "cx": cx,
#         "num": 2
#     }
#     try:
#         response = requests.get(search_url, params=params)
#         data = response.json()
#         results = data.get("items", [])
#         if not results:
#             return "No relevant US GAAP information found on the web."
#         top = results[0]
#         return f"{top.get('title')}\n{top.get('snippet')}\n{top.get('link')}"
#     except Exception as e:
#         return f"Web search error: {str(e)}"

async def web_search_us_gaap(query: str, provider: str) -> list[dict]:
    """
    provider = "gpt" (default) | "google"
    """

    # ======================================================
    # GPT WEB SEARCH
    # ======================================================
    if provider.lower() == "gpt":
        try:
            response = await openai_client.client.responses.create(
                model="gpt-4o-mini",
                tools=[{"type": "web_search", "external_web_access": True}],
                tool_choice={"type": "web_search"},
                input=f"""
                    Find 3 authoritative US GAAP references for: {query}.
                    Provide 1–2 sentence snippet for each.
                    Format strictly as:

                    [Title](URL) - snippet
                """,
                temperature=0.4,
                max_output_tokens=400,
            )
            
            text = getattr(response, "output_text", str(response))
            logger.info(f"GPT US GAAP search response: {text}")

            pattern = re.compile(r"\[([^\]]+)\]\((https?://[^\)]+)\)")
            matches = list(pattern.finditer(text))

            results = []

            for idx, match in enumerate(matches):
                if len(results) == 3:   # ✅ TOP 3 ONLY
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
                    "snippet": snippet
                })

            return results

        except Exception as e:
            logger.warning(f"GPT US GAAP search failed: {e}, Falling back to Google.")
            return web_search_us_gaap(query, provider="google")
        
    if provider.lower() == "claude":
        prompt= f"""
            Find the top 3 US GAAP references for: {query}

            For each result, provide:
            - Title
            - URL
            - Short snippet (1–2 lines)
            Format clearly and concisely.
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
            logger.info(f"Claude US GAAP search response: {results}")
            return results[:3]

        except Exception as e:
            logger.warning(f"Claude US GAAP search failed: {e}, Falling back to GPT.")
            return await web_search_us_gaap(query, provider="google")

    # ======================================================
    # GOOGLE SEARCH
    # ======================================================
    if provider.lower() == "google":
        try:
            search_url = "https://www.googleapis.com/customsearch/v1"
            params = {
                "q": query + " US GAAP",
                "key": os.getenv("GOOGLE_API_KEY"),
                "cx": os.getenv("GOOGLE_CX"),
                "num": 3,
            }

            response = requests.get(search_url, params=params, timeout=5)
            response.raise_for_status()
            data = response.json()
            logger.info(f"Google US GAAP search response: {data}")
            items = data.get("items", [])
            results = []

            for item in items[:3]:
                results.append({
                    "title": item.get("title", ""),
                    "link": item.get("link", ""),
                    "snippet": item.get("snippet", ""),
                    "source": "google"
                })

            return results

        except Exception as ge:
            logger.error(f"Google US GAAP search failed: {ge}")
            return []

# async def measure_latency_gpt(prompt: str = "Ping") -> float:
#     start = time.time()
#     try:
#         # Run synchronous OpenAI call in a separate thread to make it async-safe
#         response = await openai_client.client.responses.create(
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
#         return float('inf')  # fail → infinite latency

    
# async def update_fastest_provider():
#     global FASTEST_PROVIDER, LAST_LATENCY_CHECK
#     now = time.time()
#     test_prompt = "Ping"

#     # Measure latency concurrently
#     claude_task = asyncio.create_task(measure_latency_claude(test_prompt, test_prompt))
#     gpt_task = asyncio.create_task(measure_latency_gpt(test_prompt))
#     gemini_task = asyncio.create_task(measure_latency_gemini(test_prompt, test_prompt))

#     claude_latency, gpt_latency, gemini_latency = await asyncio.gather(
#         claude_task, gpt_task, gemini_task
#     )

#     # Determine fastest
#     latencies = {
#         "claude": claude_latency,
#         "gpt": gpt_latency,
#         "gemini": gemini_latency
#     }

#     FASTEST_PROVIDER = min(latencies, key=latencies.get)
#     LAST_LATENCY_CHECK = now

#     logger.info(
#         f"Fastest provider updated: {FASTEST_PROVIDER} "
#         f"(Claude = {claude_latency:.3f}s, GPT={gpt_latency:.3f}s, Gemini={gemini_latency:.3f}s)"
#     )

# @app.post("/journal", response_model=QueryResponse)
# async def process_journal_query(request: QueryRequest, background_tasks: BackgroundTasks):
#     session_state = session_manager.get_or_create_session(request.session_id)
#     background_tasks.add_task(session_manager.cleanup_old_sessions)

#     # Append current query to session history
#     session_state.history.append(request.content)
#     if len(session_state.history) > MAX_HISTORY_LENGTH:
#         session_state.history.pop(0)
#     await update_fastest_provider()
#     # AI-based detection for US GAAP/accounting queries
#     if await is_us_gaap_query_ai(request.content):
#         web_result = await web_search_us_gaap(request.content, request.provider)
#         ai_prompt = (
#             f"User query: {request.content}\n"
#             f"Web search result:\n{web_result}\n\n"
#             "Using the above web information and your own knowledge, provide a detailed, GAAP-compliant journal entry and explanation for the user. "
#             "If the web result is relevant, summarize and expand on it. If not, answer as best as you can."
#         )
#         claude_system_prompt = f"""
#             You are an expert accounting assistant specializing in US GAAP-compliant journal entries and financial reporting.
#             Use the web search results and your own knowledge to provide a detailed, GAAP-compliant journal entry and explanation for the user.
#             If the web result is relevant, summarize and expand on it. If not, answer as best as you can.
#         """
#         gemini_system_prompt = f"""
#             You are an expert accounting assistant specializing in US GAAP-compliant journal entries and financial reporting.
#             Use the web search results and your own knowledge to provide a detailed, GAAP-compliant journal entry and explanation for the user.
#             If the web result is relevant, summarize and expand on it. If not, answer as best as you can.
#         """ 
#         user_prompt = ai_prompt
#         try:
#             # Dynamic switching based on latency
#             if FASTEST_PROVIDER == "claude":
#                 response_content = await claude_client.chat(
#                     system_prompt=claude_system_prompt,
#                     user_prompt=user_prompt,
#                     temperature=0.3
#                 )
#                 logger.info("Using Claude for US GAAP query")
               
#             elif FASTEST_PROVIDER == "gemini":
#                 response_content = await gemini_client.chat(
#                     system_prompt=gemini_system_prompt,
#                     user_prompt=user_prompt,
#                     temperature=0.3
#                 )
#                 logger.info("Using Gemini for US GAAP query")
#             else:
#                 response_content = await openai_client.get_completion(
#                     messages=[
#                         {"role": "system", "content": ai_prompt}
#                     ],
#                     temperature=0.3
#                 )
#                 logger.info("Using GPT for US GAAP query")
#         except Exception:
#             # fallback to the other provider
#             if FASTEST_PROVIDER == "claude":
#                 response_content = await openai_client.get_completion(
#                     messages=[
#                         {"role": "system", "content": ai_prompt}
#                     ],
#                     temperature=0.3
#                 )
#                 logger.info("Using GPT for US GAAP query")
#             elif FASTEST_PROVIDER == "gemini":
#                 response_content = await openai_client.get_completion(
#                     messages=[
#                         {"role": "system", "content": ai_prompt}
#                     ],
#                     temperature=0.3
#                 )
#                 logger.info("Using Gemini for US GAAP query")
#             else:
#                 response_content = await claude_client.chat(
#                     system_prompt=claude_system_prompt,
#                     user_prompt=user_prompt,
#                     temperature=0.3
#                 )
#                 logger.info("Using Claude for US GAAP query")

#         session_state.last_response = response_content
#         session_state.context = response_content
#         session_state.query_types.append('accounting')

#         analysis = await analyze_response(request.content, session_state.history, response_content)
#         return QueryResponse(
#             response=response_content,
#             query_type='accounting',
#             created_at=str(datetime.now()),
#             status="success",
#             analysis=str(analysis),
#             session_history=session_state.history[-3:],
#             session_id=request.session_id
#         )

#     # Non-US GAAP/general queries
#     query_type = analyze_query_type(request.content)
#     system_prompt, user_prompt = create_claude_prompts(request.content, query_type, session_state)
#     system_prompt_gemini, user_prompt_gemini = create_gemini_prompts(request.content, query_type, session_state)

#     if len(session_state.history) == 0:
#         response_content = (
#             "Could you clarify what you'd like me to explain again? "
#             "It seems you might be referring to something specific, but this is the first query in our conversation. "
#             "Providing more detail will help me give a tailored response."
#         )
#     else:
#         is_repeated_query = len(session_state.history) > 1 and session_state.history[-2] == request.content
#         relevant_history = session_state.history[-3:] if is_repeated_query else [request.content]

#         try:
#             # Dynamic switching
#             if FASTEST_PROVIDER == "claude":
#                 response_content = await claude_client.chat(
#                     system_prompt=system_prompt,
#                     user_prompt=user_prompt,
#                     temperature=0.5
#                 )
#                 logger.info("Using Claude for general query")
#             elif FASTEST_PROVIDER == "gemini":
#                 response_content = await gemini_client.chat(
#                     system_prompt=system_prompt,
#                     user_prompt=user_prompt,
#                     temperature=0.5
#                 )
#                 logger.info("Using Gemini for general query")
#             else:
#                 response_content = await openai_client.get_completion(
#                     messages=[
#                         {"role": "system", "content": system_prompt},
#                         {"role": "user", "content": user_prompt}
#                     ],
#                     temperature=0.5
#                 )
#                 logger.info("Using GPT for general query")
#         except Exception:
#             # fallback to the other provider
#             if FASTEST_PROVIDER == "claude":
#                 response_content = await openai_client.get_completion(
#                     messages=[
#                         {"role": "system", "content": system_prompt},
#                         {"role": "user", "content": user_prompt}
#                     ],
#                     temperature=0.5
#                 )
#                 logger.info("Using GPT for general query")
#             elif FASTEST_PROVIDER == "gemini":
#                 response_content = await openai_client.get_completion(
#                     messages=[
#                         {"role": "system", "content": system_prompt},
#                         {"role": "user", "content": user_prompt}
#                     ],
#                     temperature=0.5
#                 )
#                 logger.info("Using GPT for general query")
#             else:
#                 response_content = await claude_client.chat(
#                     system_prompt=system_prompt,
#                     user_prompt=user_prompt,
#                     temperature=0.5
#                 )

#     # Update session state
#     session_state.last_response = response_content
#     session_state.context = response_content
#     session_state.query_types.append(query_type)

#     analysis = await analyze_response(request.content, session_state.history, response_content)

#     return QueryResponse(
#         response=response_content,
#         query_type=query_type,
#         created_at=str(datetime.now()),
#         status="success",
#         analysis=str(analysis),
#         session_history=session_state.history[-3:],
#         session_id=request.session_id
#     )

async def fetch_from_gpt_journal(prompt: str):
    start = time.time()
    try:
        result = await openai_client.get_completion(
            messages=[{"role":"system","content":prompt}],
            temperature=0.3,
        )
        text = result["text"]
        usage = result["usage"]

        input_tokens = usage.input_tokens
        output_tokens = usage.output_tokens
        total_tokens = usage.total_tokens   
        logger.info(
            f"GPT Tokens → input={input_tokens}, output={output_tokens}, total={total_tokens}"
        )    
        elapsed = time.time() - start
        return "gpt", text, elapsed
    except Exception as e:
        elapsed = time.time() - start
        return "gpt", f"Error: {e}", elapsed

async def fetch_from_claude_journal(system_prompt: str, user_prompt: str):
    start = time.time()
    try:
        result = await claude_client.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.3,
            max_tokens=800
        )

        text = result["text"]
        usage = result["usage"]

        input_tokens = usage.input_tokens
        output_tokens = usage.output_tokens

        logger.info(
            f"Claude Tokens → input={input_tokens}, output={output_tokens}"
        )

        elapsed = time.time() - start
        return "claude", text, elapsed

    except Exception as e:
        elapsed = time.time() - start
        return "claude", f"Error: {e}", elapsed


async def fetch_from_gemini_journal(system_prompt: str, user_prompt: str):
    start = time.time()
    try:
        response = await gemini_client.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.3,
            max_tokens=800
        )
        elapsed = time.time() - start
        return "gemini", response, elapsed
    except Exception as e:
        elapsed = time.time() - start
        return "gemini", f"Error: {e}", elapsed


# -------------------- INSTANT THINKING FUNCTIONS --------------------
async def fetch_from_gpt_journal_instant_thinking(prompt: str):
    start = time.time()
    try:
        # Use OpenAI client directly for instant thinking with optimized parameters
        response = await openai_client.client.responses.create(
            model="gpt-4o-mini",
            input=prompt,
            temperature=0.2,
            max_output_tokens=250
        )
        text = response.output_text.strip()
        elapsed = time.time() - start
        return "gpt", text, elapsed
    except Exception as e:
        elapsed = time.time() - start
        return "gpt", f"Error: {e}", elapsed


async def fetch_from_claude_journal_instant_thinking(system_prompt: str, user_prompt: str):
    start = time.time()
    try:
        result = await claude_client.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.2,
            max_tokens=250
        )
        text = result["text"]
        elapsed = time.time() - start
        return "claude", text, elapsed
    except Exception as e:
        elapsed = time.time() - start
        return "claude", f"Error: {e}", elapsed


async def fetch_from_gemini_journal_instant_thinking(system_prompt: str, user_prompt: str):
    start = time.time()
    try:
        response = await gemini_client.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.2,
            max_tokens=250,
            max_retries=1
        )
        elapsed = time.time() - start
        return "gemini", response, elapsed
    except Exception as e:
        elapsed = time.time() - start
        return "gemini", f"Error: {e}", elapsed


def create_instant_thinking_prompt_journal(content: str, query_type: str) -> tuple:
    """Create instant thinking prompt for journal entries - optimized for speed"""
    system_prompt = f"""INSTANT THINKING MODE - Journal Entry Assistant

QUERY TYPE: {query_type}
RULES:
- CASUAL: Respond naturally (1-2 sentences). NO structure.
- JOURNAL REQUEST: Quick analysis → Direct journal entry → Brief explanation (100-200 words max).
- Prioritize speed over detail
- Provide concise, accurate journal entries"""

    user_prompt = f"Query: {content}\nProvide quick journal entry solution:"
    return system_prompt, user_prompt


# -------------------------------
# DEEP RESEARCH - Web Search Functions
# -------------------------------
async def deep_research_web_search_journal(query: str, provider: str = "gpt") -> list[dict]:
    """Perform comprehensive web search for deep research - industry-level sources"""
    import requests
    import re
    if provider.lower() == "gpt":
        try:
            response = await openai_client.client.responses.create(
                model="gpt-4o-mini",
                tools=[{"type": "web_search", "external_web_access": True}],
                tool_choice={"type": "web_search"},
                input=f"""
                    Find 5-7 authoritative, industry-level sources for: {query}
                    Focus on: Industry reports, academic research, professional publications, recent trends, expert opinions.
                    Format as: [Title](URL) - insights
                """,
                temperature=0.3,
                max_output_tokens=2048,
            )
            text = getattr(response, "output_text", str(response))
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
            logger.warning(f"GPT deep research search failed: {e}, Falling back to Google.")
            return await deep_research_web_search_journal(query, provider="google")
    
    if provider.lower() == "claude":
        try:
            response = await claude_client.web_search(query=f"Find 5-7 authoritative sources for: {query}")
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
            return results[:7]
        except Exception as e:
            logger.warning(f"Claude deep research search failed: {e}, Falling back to GPT.")
            return await deep_research_web_search_journal(query, provider="gpt")
    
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


# -------------------------------
# DEEP RESEARCH - Prompt Creation Functions
# -------------------------------
def create_deep_research_prompt_journal(content: str, query_type: str, search_results: List[Dict]) -> tuple:
    """Create deep research prompt for journal entries with web search results"""
    sources_text = ""
    if search_results:
        sources_text = "\n\nRESEARCH SOURCES:\n"
        for idx, result in enumerate(search_results, 1):
            sources_text += f"\n{idx}. [{result.get('title', 'Untitled')}]({result.get('link', '')})\n"
            sources_text += f"   {result.get('snippet', '')}\n"
    
    system_prompt = f"""You are an EXPERT RESEARCH ANALYST conducting industry-level deep research for accounting/journal entries.

QUERY TYPE: {query_type}

INSTRUCTIONS:
1. SYNTHESIZE: Analyze ALL sources and identify key patterns, trends, and insights
2. INDUSTRY CONTEXT: Provide industry-level analysis, benchmarks, and standards
3. MULTI-PERSPECTIVE: Present different viewpoints from sources
4. DATA-DRIVEN: Include statistics and quantitative insights
5. RECENT TRENDS: Highlight current trends and future implications
6. COMPREHENSIVE: Cover all major aspects
7. CITATIONS: Reference sources when making claims (use source numbers)
8. STRUCTURE: Executive Summary → Key Findings → Industry Analysis → Trends → Expert Insights → Conclusion → Journal Entry (if applicable)

Provide comprehensive, industry-level research report based on sources above."""
    
    user_prompt = f"""
RESEARCH QUERY:
{content}

{sources_text}

Provide comprehensive, industry-level research report with detailed analysis and journal entry if applicable.
""".strip()
    
    return system_prompt, user_prompt


# -------------------------------
# DEEP RESEARCH - Fetch Functions
# -------------------------------
async def fetch_from_gpt_journal_deep_research(prompt: str):
    """Fetch from GPT with deep research settings (higher token limit)"""
    start = time.time()
    try:
        response = await openai_client.client.responses.create(
            model="gpt-4o-mini",
            input=prompt,
            temperature=0.3,
            max_output_tokens=2000
        )
        elapsed = time.time() - start
        return "gpt", response.output_text.strip(), elapsed
    except Exception as e:
        elapsed = time.time() - start
        return "gpt", f"Error: {e}", elapsed


async def fetch_from_claude_journal_deep_research(system_prompt: str, user_prompt: str):
    """Fetch from Claude with deep research settings"""
    start = time.time()
    try:
        result = await claude_client.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.3,
            max_tokens=2000
        )
        text = result["text"]
        elapsed = time.time() - start
        return "claude", text, elapsed
    except Exception as e:
        elapsed = time.time() - start
        return "claude", f"Error: {e}", elapsed


async def fetch_from_gemini_journal_deep_research(system_prompt: str, user_prompt: str):
    """Fetch from Gemini with deep research settings"""
    start = time.time()
    try:
        if not ENABLE_GEMINI:
            raise RuntimeError("Gemini is currently disabled via feature flag")
        response = await gemini_client.chat(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.3,
            max_tokens=2000,
            max_retries=2
        )
        text = response.strip() if isinstance(response, str) else str(response).strip()
        elapsed = time.time() - start
        return "gemini", text, elapsed
    except RuntimeError as e:
        elapsed = time.time() - start
        return "gemini", f"Error: {e}", elapsed
    except Exception as e:
        elapsed = time.time() - start
        return "gemini", f"Error: {e}", elapsed


async def deep_research_handler_journal(content: str, query_type: str, provider: Optional[str] = None) -> tuple:
    """Handle deep research mode with web search and comprehensive analysis"""
    logger.info(f"[DEEP RESEARCH] Mode activated for query: {content}")
    
    # Step 1: Perform web search
    search_provider = provider if provider else "gpt"
    search_results = await deep_research_web_search_journal(content, provider=search_provider)
    if not search_results:
        search_results = await deep_research_web_search_journal(content, provider="google")
    
    logger.info(f"[DEEP RESEARCH] Found {len(search_results)} research sources")
    
    # Step 2: Prepare prompts with search results
    system_prompt, user_prompt = create_deep_research_prompt_journal(content, query_type, search_results)
    
    # Step 3: If specific provider requested, use only that
    if provider:
        if provider == "gpt":
            return await fetch_from_gpt_journal_deep_research(user_prompt)
        elif provider == "claude":
            return await fetch_from_claude_journal_deep_research(system_prompt, user_prompt)
        elif provider == "gemini":
            if not ENABLE_GEMINI:
                logger.warning("Gemini is disabled, falling back to GPT for deep research")
                return await fetch_from_gpt_journal_deep_research(user_prompt)
            return await fetch_from_gemini_journal_deep_research(system_prompt, user_prompt)
    
    # Step 4: Otherwise, run all models in parallel
    tasks = [
        asyncio.create_task(fetch_from_gpt_journal_deep_research(user_prompt)),
        asyncio.create_task(fetch_from_claude_journal_deep_research(system_prompt, user_prompt)),
    ]
    if ENABLE_GEMINI:
        tasks.append(asyncio.create_task(fetch_from_gemini_journal_deep_research(system_prompt, user_prompt)))
    
    result = await pick_first_valid_response(tasks)
    return result


@app.post("/journal", response_model=QueryResponse)
async def process_journal_query(request: QueryRequest, background_tasks: BackgroundTasks):
    session_id = request.session_id
    set_session_id(session_id)
    log_request(logger, "POST /journal", {
        "content": (getattr(request, "content", "") or "")[:300],
        "provider": getattr(request, "provider", None),
        "use_web_search": getattr(request, "use_web_search", False),
        "session_id": session_id,
    }, session_id)
    session_state = session_manager.get_or_create_session(request.session_id)
    background_tasks.add_task(session_manager.cleanup_old_sessions)

    # Append current query to session history
    session_state.history.append(request.content)
    if len(session_state.history) > MAX_HISTORY_LENGTH:
        session_state.history.pop(0)

    # -------------------------
    # Check if only web search results are requested
    # -------------------------
    if request.use_web_search:
        logger.info(f"Web search mode activated for query: {request.content}")
        search_results = await web_search_us_gaap(request.content, provider="google")
        
        # Format search results for prompt with links
        search_context = ""
        if search_results:
            search_context = "\n\n### RELEVANT WEB SOURCES:\n"
            for idx, result in enumerate(search_results, 1):
                title = result.get('title', 'N/A')
                url = result.get('url', 'N/A')
                snippet = result.get('snippet', 'N/A')
                search_context += f"\n{idx}. **{title}**\n"
                search_context += f"   Link: {url}\n"
                search_context += f"   Summary: {snippet}\n"
        
        # Create prompt with web search context
        query_type = await is_us_gaap_query_ai(request.content)
        query_type = "accounting" if query_type else analyze_query_type(request.content)
        
        if query_type == "accounting":
            ai_prompt = f"""
            **User Query:** {request.content}
            {search_context}
            
            **Instructions:**
            1. Using the above web search results and your accounting knowledge, provide a detailed GAAP-compliant response
            2. IMPORTANT: Always cite the sources by including the link and source number from the web results
            3. Format: Use "**Source [number]: [title](link)**" when referencing
            4. If web results are relevant, incorporate them and show the links
            5. Provide practical examples and clear explanations
            """
        else:
            ai_prompt = f"""
            **User Query:** {request.content}
            {search_context}
            
            **Instructions:**
            1. Using the above web search results and your knowledge, provide a detailed response
            2. IMPORTANT: Always cite the sources by including the link and source number from the web results
            3. Format: Use "**Source [number]: [title](link)**" when referencing
            4. If web results are relevant, incorporate them and show the links
            5. Provide practical examples and clear explanations
            """
        
        # Get AI response with web search context
        tasks = []
        
        if request.provider:
            if request.provider == "gpt":
                tasks.append(asyncio.create_task(fetch_from_gpt_journal(ai_prompt)))
            elif request.provider == "claude":
                tasks.append(asyncio.create_task(fetch_from_claude_journal(ai_prompt, ai_prompt)))
            elif request.provider == "gemini":
                if ENABLE_GEMINI:
                    tasks.append(asyncio.create_task(fetch_from_gemini_journal(ai_prompt, ai_prompt)))
                else:
                    tasks.append(asyncio.create_task(fetch_from_gpt_journal(ai_prompt)))
        else:
            tasks.append(asyncio.create_task(fetch_from_gpt_journal(ai_prompt)))
            tasks.append(asyncio.create_task(fetch_from_claude_journal(ai_prompt, ai_prompt)))
        
        if tasks:
            provider, response_content, elapsed_time = await pick_first_valid_response(tasks)
        else:
            response_content = "Unable to process request"
            provider = "unknown"
            elapsed_time = 0
        
        session_state.last_response = response_content
        session_state.context = response_content
        
        analysis = await analyze_response(request.content, session_state.history, response_content)
        
        return QueryResponse(
            response=response_content,
            query_type=query_type,
            created_at=str(datetime.now()),
            status="success",
            session_id=request.session_id,
            analysis=str(analysis),
            session_history=session_state.history[-3:]
        )

    # -------------------------------
    # Check for deep research mode
    # -------------------------------
    if request.deep_research:
        logger.info(f"Deep research mode activated for provider: {request.provider}")
        query_type = analyze_query_type(request.content)
        provider, response_content, elapsed_time = await deep_research_handler_journal(
            content=request.content,
            query_type=query_type,
            provider=request.provider
        )
        
        session_state.last_response = response_content
        session_state.context = response_content
        session_state.query_types.append(query_type)
        analysis = await analyze_response(request.content, session_state.history, response_content)
        
        return QueryResponse(
            response=response_content,
            query_type=query_type,
            created_at=str(datetime.now()),
            status="success",
            session_id=request.session_id,
            analysis=str(analysis),
            session_history=session_state.history[-3:]
        )
    
    # -------------------------------
    # Check for instant thinking mode
    # -------------------------------
    if request.instant_thinking:
        logger.info(f"Instant thinking mode activated for provider: {request.provider}")
        query_type = analyze_query_type(request.content)
        system_prompt, user_prompt = create_instant_thinking_prompt_journal(request.content, query_type)
        
        tasks = []
        if request.provider:
            if request.provider == "gpt":
                tasks.append(asyncio.create_task(fetch_from_gpt_journal_instant_thinking(user_prompt)))
            elif request.provider == "claude":
                tasks.append(asyncio.create_task(fetch_from_claude_journal_instant_thinking(system_prompt, user_prompt)))
            elif request.provider == "gemini":
                # If Gemini is disabled, fall back to GPT
                if not ENABLE_GEMINI:
                    logger.warning("Gemini is disabled, falling back to GPT for instant thinking")
                    tasks.append(asyncio.create_task(fetch_from_gpt_journal_instant_thinking(user_prompt)))
                else:
                    tasks.append(asyncio.create_task(fetch_from_gemini_journal_instant_thinking(system_prompt, user_prompt)))
        else:
            tasks = [
                asyncio.create_task(fetch_from_gpt_journal_instant_thinking(user_prompt)),
                asyncio.create_task(fetch_from_claude_journal_instant_thinking(system_prompt, user_prompt)),
            ]
            # Only include Gemini if enabled
            if ENABLE_GEMINI:
                tasks.append(asyncio.create_task(fetch_from_gemini_journal_instant_thinking(system_prompt, user_prompt)))
        
        provider, response_content, elapsed_time = await pick_first_valid_response(tasks)
        
        session_state.last_response = response_content
        session_state.context = response_content
        session_state.query_types.append(query_type)
        analysis = await analyze_response(request.content, session_state.history, response_content)
        
        return QueryResponse(
            response=response_content,
            query_type=query_type,
            created_at=str(datetime.now()),
            status="success",
            session_id=request.session_id,
            analysis=str(analysis),  # Convert dict to string to match QueryResponse model
            session_history=session_state.history[-3:]
        )

    # -------------------------------
    # Attachment context for follow-up (same session)
    # -------------------------------
    effective_content = request.content
    if getattr(session_state, "last_attachment_file_id", None):
        try:
            ctx_result = await file_rag_get_context(
                request.session_id, session_state.last_attachment_file_id, request.content,
                openai_client=openai_client.client, top_k=5
            )
            ctx = (ctx_result.get("context") or "").strip()
            summary = (ctx_result.get("summary") or "").strip()
            effective_content = build_query_with_attachment(request.content, ctx, summary)
        except Exception:
            pass

    # -------------------------------
    # Check if US GAAP query
    # -------------------------------
    is_gaap = await is_us_gaap_query_ai(request.content)
    query_type = "accounting" if is_gaap else analyze_query_type(request.content)

    # Prepare AI prompts
    if is_gaap:
        web_result = await web_search_us_gaap(request.content, provider="google")
        ai_prompt = (
            f"User query: {effective_content}\n"
            f"Web search result:\n{web_result}\n\n"
            "Using the above web information and your own knowledge, provide a detailed, GAAP-compliant journal entry and explanation for the user. "
            "If the web result is relevant, summarize and expand on it. If not, answer as best as you can."
        )
        claude_system_prompt = f"""
        You are an expert accounting assistant specializing in US GAAP-compliant journal entries and financial reporting.
        Use the web search results and your own knowledge to provide a detailed, GAAP-compliant journal entry and explanation for the user.
        If the web result is relevant, summarize and expand on it. If not, answer as best as you can.
        """
        gemini_system_prompt = claude_system_prompt
        user_prompt = ai_prompt
    else:
        # For general queries
        system_prompt, user_prompt = create_claude_prompts(effective_content, query_type, session_state)
        system_prompt_gemini, user_prompt_gemini = create_gemini_prompts(effective_content, query_type, session_state)
        ai_prompt = f"{system_prompt}\n{user_prompt}"
        claude_system_prompt = system_prompt
        gemini_system_prompt = system_prompt_gemini
        user_prompt = user_prompt_gemini if query_type == "general" else user_prompt

    # -------------------------------
    # Async fetch from all providers
    # -------------------------------
    tasks = []

    if request.provider:
            # 🔒 User explicitly selected a provider
            if request.provider == "gpt":
                tasks.append(
                    asyncio.create_task(fetch_from_gpt_journal(ai_prompt))
                )

            elif request.provider == "claude":
                tasks.append(
                    asyncio.create_task(
                        fetch_from_claude_journal(
                            claude_system_prompt, user_prompt
                        )
                    )
                )

            elif request.provider == "gemini":
                tasks.append(
                    asyncio.create_task(fetch_from_gemini_journal(gemini_system_prompt, user_prompt))
                )
    else:

        tasks = [
            asyncio.create_task(fetch_from_gpt_journal(ai_prompt)),
            asyncio.create_task(fetch_from_claude_journal(claude_system_prompt, user_prompt)),
            # asyncio.create_task(fetch_from_gemini_journal(gemini_system_prompt, user_prompt))
        ]

    provider, response_content, elapsed_time = await pick_first_valid_response(tasks)

    logger.info(f"First valid journal response from {provider} in {elapsed_time:.3f}s")

    # -------------------------------
    # Update session
    # -------------------------------
    session_state.last_response = response_content
    session_state.context = response_content
    session_state.query_types.append(query_type)

    analysis = await analyze_response(request.content, session_state.history, response_content)

    # -------------------------------
    # Return response
    # -------------------------------
    log_response(logger, "POST /journal", {"success": True, "session_id": request.session_id, "response_time_sec": round(elapsed_time, 3)}, request.session_id)
    return QueryResponse(
        response=response_content,
        query_type=query_type,
        created_at=str(datetime.now()),
        status="success",
        analysis=str(analysis),
        session_history=session_state.history[-3:],
        session_id=request.session_id,
        response_time_sec=round(elapsed_time, 3)
    )

async def analyze_response(
    current_query: str,
    history: List[str],
    response: str
) -> Dict[str, Any]:
    """
    Analyze the response using LSA and LDA for semantic and topic-based insights.
    
    Args:
        current_query (str): The current user query.
        history (List[str]): List of previous queries or responses.
        response (str): The AI's generated response.
    
    Returns:
        Dict[str, Any]: Analysis results including LSA similarity, LDA topics, 
                        response length, and query complexity.
    """
    try:
        # Ensure history has at least two elements for comparison
        previous_query = history[-2] if len(history) > 1 else ""
        previous_response = history[-1] if len(history) > 0 else ""
        
        # Calculate LSA similarity (fallback to 0.0 if inputs are insufficient)
        lsa_sim = lsa_similarity(current_query, previous_query, previous_response) if previous_query else 0.0
        
        # Perform LDA topic extraction on the response
        lda_topics = lda_topic_extraction(response) if response.strip() else []
        
        # Return the analysis results
        return {
            "LSA_Similarity": float(lsa_sim),
            "LDA_Topics": lda_topics,
            "Response_Length": len(response.strip()),
            "Query_Complexity": len(current_query.split())
        }
    except Exception as e:
        # Log the exception with detailed traceback
        logger.error(f"Error during response analysis: {str(e)}", exc_info=True)
        
        # Return default values in case of an error
        return {
            "LSA_Similarity": 0.0,
            "LDA_Topics": [],
            "Response_Length": len(response.strip()) if response else 0,
            "Query_Complexity": len(current_query.split()) if current_query else 0
        }


@app.post("/journal/query-with-attachment", response_model=QueryResponse)
async def process_journal_with_attachment(
    content: str = Form(...),
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(None),
    provider: Optional[str] = Form(None),
    background_tasks: BackgroundTasks = None,
):
    """Journal query with uploaded file (PDF, image, DOCX, TXT). Uses file_rag."""
    try:
        if not file.filename or not file.filename.strip():
            raise HTTPException(status_code=400, detail="File is required")
        sid = session_id if session_id and session_id.strip() else str(uuid4())
        logger.info(f"[JOURNAL-ATTACHMENT] Session ID: {sid}")
        session_state = session_manager.get_or_create_session(sid)
        if background_tasks:
            background_tasks.add_task(session_manager.cleanup_old_sessions)
        session_state.history.append(content)
        if len(session_state.history) > MAX_HISTORY_LENGTH:
            session_state.history.pop(0)

        file_id = str(uuid4())
        ext = os.path.splitext(file.filename)[1] or ""
        save_path = os.path.join(ATTACHMENT_TEMP_DIR, f"{file_id}{ext}")
        with open(save_path, "wb") as f:
            f.write(await file.read())
        try:
            await file_rag_process_upload(save_path, file.filename, content_type=file.content_type, session_id=sid, file_id=file_id, openai_client=openai_client.client)
            ctx_result = await file_rag_get_context(sid, file_id, content, openai_client=openai_client.client, top_k=5)
            context = (ctx_result.get("context") or "").strip()
            summary = (ctx_result.get("summary") or "").strip()
        finally:
            if os.path.isfile(save_path):
                try:
                    os.remove(save_path)
                except Exception:
                    pass
        session_state.last_attachment_file_id = file_id
        effective_content = build_query_with_attachment(content, context, summary)
        is_gaap = await is_us_gaap_query_ai(content)
        query_type = "accounting" if is_gaap else analyze_query_type(content)
        if is_gaap:
            web_result = await web_search_us_gaap(content, provider="google")
            ai_prompt = f"User query: {effective_content}\nWeb search result:\n{web_result}\n\nUsing the above web information and your own knowledge, provide a detailed, GAAP-compliant journal entry and explanation."
            claude_system_prompt = "You are an expert accounting assistant specializing in US GAAP-compliant journal entries."
            gemini_system_prompt = claude_system_prompt
            user_prompt = ai_prompt
        else:
            system_prompt, user_prompt = create_claude_prompts(effective_content, query_type, session_state)
            system_prompt_gemini, user_prompt_gemini = create_gemini_prompts(effective_content, query_type, session_state)
            ai_prompt = f"{system_prompt}\n{user_prompt}"
            claude_system_prompt = system_prompt
            gemini_system_prompt = system_prompt_gemini
            user_prompt = user_prompt_gemini if query_type == "general" else user_prompt
        tasks = []
        if provider and provider.strip() and provider in ("gpt", "claude", "gemini"):
            if provider == "gpt":
                tasks.append(asyncio.create_task(fetch_from_gpt_journal(ai_prompt)))
            elif provider == "claude":
                tasks.append(asyncio.create_task(fetch_from_claude_journal(claude_system_prompt, user_prompt)))
            elif provider == "gemini":
                tasks.append(asyncio.create_task(fetch_from_gemini_journal(gemini_system_prompt, user_prompt)))
        else:
            tasks = [
                asyncio.create_task(fetch_from_gpt_journal(ai_prompt)),
                asyncio.create_task(fetch_from_claude_journal(claude_system_prompt, user_prompt)),
            ]
        provider_used, response_content, elapsed_time = await pick_first_valid_response(tasks)
        session_state.last_response = response_content
        session_state.context = response_content
        session_state.query_types.append(query_type)
        analysis = await analyze_response(content, session_state.history, response_content)
        return QueryResponse(
            response=response_content,
            query_type=query_type,
            created_at=str(datetime.now()),
            status="success",
            analysis=str(analysis),
            session_history=session_state.history[-3:],
            session_id=sid,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Journal query-with-attachment error: {e}")
        raise HTTPException(status_code=500, detail="Attachment query failed")
