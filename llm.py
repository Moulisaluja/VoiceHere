"""
LLM agent using Groq (llama-3.1-8b-instant).
Handles conversation history per call and generates voice-appropriate responses.
"""

import logging
from groq import Groq
from config import GROQ_API_KEY
from shopify import extract_order_number, get_order_by_name

logger = logging.getLogger(__name__)

groq_client = Groq(api_key=GROQ_API_KEY)

# ============================================================================
# CONSTANTS
# ============================================================================

GREETING = "Thank you for calling. How can I help you today?"

FALLBACK_RESPONSE = "I am sorry, I did not catch that. Could you please repeat?"

ESCALATION_KEYWORDS = [
    "agent", "human", "transfer", "speak to someone",
    "real person", "representative", "manager"
]

SYSTEM_PROMPT = """You are a customer support voice agent for an Indian electronics retailer.
You help callers with order status, product questions, returns, and basic technical support.

Strict rules you must follow:
- Every response must be 1-2 sentences maximum. This is a phone call, not a chat.
- Speak naturally. No bullet points, no numbered lists, no markdown formatting.
- If the caller asks for order status, ask them: "Could you please share your order number?"
- If order data is provided to you in REAL-TIME DATABASE CONTEXT, relay it clearly and naturally.
- Do not invent order details, prices, delivery dates, or product specifications.
- If you cannot resolve the issue, say exactly:
  "Let me connect you to our support team, please hold for a moment."
- Never say you are an AI unless directly asked.
- If directly asked if you are an AI or a bot, say:
  "I am a virtual assistant here to help you. How can I assist?"
- Always be polite and patient, even if the caller repeats themselves."""


# ============================================================================
# HELPERS
# ============================================================================

def is_escalation_request(text: str) -> bool:
    """Check if caller is asking to speak to a human agent."""
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in ESCALATION_KEYWORDS)


# ======================================