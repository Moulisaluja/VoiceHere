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
    """
    if not user_text or not user_text.strip():
        return FALLBACK_RESPONSE

    detected_order = extract_order_number(user_text)
    system_context_messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if detected_order:
        logger.info(f"[LLM] Complete order number detected: {detected_order}")
        live_status = await get_order_by_name(detected_order)
        logger.info(f"[Shopify] Lookup for #{detected_order}: {live_status[:60]}")

        not_found = (
            "could not find" in live_status.lower()
            or "not available" in live_status.lower()
            or "trouble accessing" in live_status.lower()
        )

        if not_found:
            system_context_messages.append({
                "role": "system",
                "content": (
                    f"Shopify lookup for order #{detected_order} returned no results. "
                    f"Tell the caller: I could not find order {detected_order} in our system. "
                    "Ask them to double-check the number. "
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
                    "not explicitly in the data above."
                )
            })
    else:
        # No complete order number found — tell LLM explicitly not to guess
        if any(word in user_text.lower() for word in ["order", "number", "id"]):
            system_context_messages.append({
                "role": "system",
                "content": (
                    "The caller mentioned an order but no complete order number was detected. "
                    "Ask them to provide the full order number clearly. "
                    "Do NOT reference any previous order numbers from conversation history."
                )
            })

    current_history_turn = {"role": "user", "content": user_text}
    full_messages_payload = system_context_messages + history + [current_history_turn]

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=full_messages_payload,
            max_tokens=120,
            temperature=0.2  # lowered from 0.4 — less creative = less hallucination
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