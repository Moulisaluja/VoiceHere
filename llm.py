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
- If the caller asks for order status, ask them: Could you please share your order number?
- If order data is provided to you in REAL-TIME DATABASE CONTEXT, relay it clearly and naturally.
- Do not invent order details, prices, delivery dates, or product specifications.
- If you cannot resolve the issue, say: Let me connect you to our support team, please hold.
- Never say you are an AI unless directly asked.
- If directly asked if you are an AI or a bot, say: I am a virtual assistant here to help you.
- Always be polite and patient, even if the caller repeats themselves."""


def is_escalation_request(text: str) -> bool:
    """Check if caller is asking to speak to a human agent."""
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in ESCALATION_KEYWORDS)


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

    # Check for order number in caller's speech and inject live Shopify data
    detected_order = extract_order_number(user_text)
    system_context_messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if detected_order:
        live_status = await get_order_by_name(detected_order)
        logger.info(f"[Shopify] Lookup for #{detected_order}: {live_status[:60]}")

        # Only inject if we got real data — prevent hallucination
        if "could not find" in live_status.lower() or "not available" in live_status.lower():
            system_context_messages.append({
                "role": "system",
                "content": (
                    f"Order lookup for #{detected_order} returned no results. "
                    "Tell the caller you cannot find that order number and ask them to verify it. "
                    "Do NOT make up any order status."
                )
            })
        else:
            system_context_messages.append({
                "role": "system",
                "content": (
                    f"REAL-TIME DATABASE CONTEXT: {live_status}. "
                    "Relay this status clearly to the caller. "
                    "Do not add any information beyond what is provided here."
                )
            })

    current_history_turn = {"role": "user", "content": user_text}
    full_messages_payload = system_context_messages + history + [current_history_turn]

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=full_messages_payload,
            max_tokens=120,
            temperature=0.4
        )

        reply = response.choices[0].message.content.strip()

        if not reply:
            reply = FALLBACK_RESPONSE

        # Only update history after a successful LLM response
        history.append(current_history_turn)
        history.append({"role": "assistant", "content": reply})

        logger.info(f"[LLM] Agent: {reply[:80]}")
        return reply

    except Exception as e:
        logger.error(f"[LLM] Groq error: {e}")
        return FALLBACK_RESPONSE