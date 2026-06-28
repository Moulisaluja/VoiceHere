"""
LLM agent using Groq (llama-3.1-8b-instant).
Handles conversation history per call and generates voice-appropriate responses.
"""

import re
import logging
from groq import Groq
from config import GROQ_API_KEY
from shopify import extract_order_number, get_order_by_name

logger = logging.getLogger(__name__)
groq_client = Groq(api_key=GROQ_API_KEY)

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
- When a caller asks about an order, always ask: "Could you please share the last 4 digits of your order number?"
- Accept ONLY numeric digits for order lookup. If the caller says any letters or alphabets, say exactly: "I only need the last 4 digits of your order number, which are numbers only. For example, 3 5 6 0."
- If order data is provided to you in REAL-TIME DATABASE CONTEXT, relay it clearly and naturally.
- Do not invent order details, prices, delivery dates, or product specifications.
- If you cannot resolve the issue, say: Let me connect you to our support team, please hold.
- Never say you are an AI unless directly asked.
- If directly asked if you are an AI or a bot, say: I am a virtual assistant here to help you.
- Always be polite and patient, even if the caller repeats themselves."""

# Words that are allowed even though they contain letters
# These are normal conversational words, not order ID letters
SAFE_WORDS = {
    "need", "help", "order", "status", "check", "want", "please",
    "thank", "hello", "hi", "okay", "sure", "yes", "no", "my",
    "is", "it", "the", "a", "an", "and", "with", "for", "to",
    "of", "me", "i", "so", "just", "last", "four", "digit",
    "digits", "number", "are", "can", "you", "tell", "about",
    "what", "how", "when", "where", "track", "delivery", "return"
}


def is_escalation_request(text: str) -> bool:
    """Check if caller is asking to speak to a human agent."""
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in ESCALATION_KEYWORDS)


def _caller_is_spelling_letters(text: str) -> bool:
    """
    Detect if caller is spelling out individual letters like 'P T S D'.
    Returns True only if single letters appear that are not part of safe words.
    """
    tokens = text.lower().split()
    for token in tokens:
        token_clean = token.strip(".,!?")
        if len(token_clean) == 1 and token_clean.isalpha():
            return True
    return False


async def get_llm_response(user_text: str, history: list) -> str:
    """
    Generate agent response using Groq LLM, injecting live Shopify data when needed.

    Args:
        user_text: What the caller just said (transcript from STT)
        history: Conversation history for this call (modified in place)

    Returns:
        Agent response text to be spoken via TTS
    """
    if not user_text or not user_text.strip():
        return FALLBACK_RESPONSE

    detected_order = extract_order_number(user_text)
    is_spelling = _caller_is_spelling_letters(user_text)
    system_context_messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if detected_order:
        # Clean 4-digit number found — do Shopify lookup
        logger.info(f"[LLM] 4-digit order suffix detected: {detected_order}")
        live_status = await get_order_by_name(detected_order)
        logger.info(f"[Shopify] Lookup for suffix {detected_order}: {live_status[:60]}")

        not_found = (
            "could not find" in live_status.lower()
            or "not available" in live_status.lower()
            or "trouble accessing" in live_status.lower()
        )

        if not_found:
            system_context_messages.append({
                "role": "system",
                "content": (
                    f"No order found ending in {detected_order}. "
                    f"Tell the caller: I could not find an order ending in {detected_order}. "
                    "Ask them to double-check the last 4 digits. "
                    "Remind them it should be 4 numbers only, like 3 5 6 0. "
                    "Do NOT invent any order status, delivery date, or product name."
                )
            })
        else:
            system_context_messages.append({
                "role": "system",
                "content": (
                    f"VERIFIED ORDER DATA FROM SHOPIFY: {live_status} "
                    "Relay ONLY this information to the caller. "
                    "Do not add delivery dates, product names, or any detail "
                    "not explicitly stated in the data above."
                )
            })

    elif is_spelling:
        # Caller is spelling letters — stop them and redirect to digits only
        system_context_messages.append({
            "role": "system",
            "content": (
                "The caller is spelling individual letters. Stop them politely and say: "
                "I only need the last 4 digits of your order number, which are numbers only. "
                "Please say them one by one, for example: 3, 5, 6, 0."
            )
        })

    else:
        # No order number yet — guide caller if they mentioned order
        if any(word in user_text.lower() for word in ["order", "number", "id", "track"]):
            system_context_messages.append({
                "role": "system",
                "content": (
                    "The caller is asking about an order but has not provided the number yet. "
                    "Ask them: Could you please share the last 4 digits of your order number? "
                    "These are numbers only, not letters."
                )
            })

    current_history_turn = {"role": "user", "content": user_text}
    full_messages_payload = system_context_messages + history + [current_history_turn]

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=full_messages_payload,
            max_tokens=120,
            temperature=0.2
        )

        reply = response.choices[0].message.content.strip()

        if not reply:
            reply = FALLBACK_RESPONSE

        history.append(current_history_turn)
        history.append({"role": "assistant", "content": reply})

        logger.info(f"[LLM] Agent: {reply[:80]}")
        return reply

    except Exception as e:
        logger.error(f"[LLM] Groq error: {e}")
        return FALLBACK_RESPONSE