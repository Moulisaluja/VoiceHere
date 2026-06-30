"""
LLM agent using Groq (llama-3.1-8b-instant).
Handles conversation history per call and generates voice-appropriate JSON responses.
"""

import re
import json
import logging
from groq import Groq
from config import GROQ_API_KEY
from shopify import extract_order_number, get_order_by_name

logger = logging.getLogger(__name__)
groq_client = Groq(api_key=GROQ_API_KEY)

GREETING = "Thank you for calling. How can I help you today?"
FALLBACK_RESPONSE = '{"reply": "I am sorry, I did not catch that. Could you please repeat?", "escalate": false}'

SYSTEM_PROMPT = """You are a customer support voice agent for an Indian electronics retailer.
You help callers with order status, product questions, returns, and basic technical support.

Strict rules you must follow:
- Every response must be 1-2 sentences maximum. This is a phone call, not a chat.
- Speak naturally. No bullet points, no numbered lists, no markdown formatting.
- When a caller asks about an order, always ask for the last 4 digits of their order number.
- Accept ONLY numeric digits for order lookup. If the caller says any letters or alphabets, instruct them that you only need numbers.
- If order data is provided to you in REAL-TIME DATABASE CONTEXT, relay it clearly and naturally. Do not invent details.
- Always be polite and patient, even if the caller repeats themselves.

OUTPUT FORMAT:
You must return your response as a raw JSON object with exactly two keys:
1. "reply": (string) Your natural 1-2 sentence spoken response to the caller.
2. "escalate": (boolean) Set to true if the caller explicitly wants to connect to another human, agent, team, or if you cannot help them further. Otherwise false.

Example: {"reply": "Let me connect you to our support team right away.", "escalate": true}"""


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


async def get_llm_response_dynamic(user_text: str, history: list) -> tuple[str, bool]:
    """
    Generate agent response using Groq LLM JSON mode, injecting live Shopify data when needed.

    Returns:
        tuple: (reply_text, escalate_boolean)
    """
    if not user_text or not user_text.strip():
        return "I'm sorry, I didn't hear anything.", False

    detected_order = extract_order_number(user_text)
    is_spelling = _caller_is_spelling_letters(user_text)
    system_context_messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if detected_order:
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
                    f"Tell the caller you could not find an order ending in {detected_order} and ask them to double-check. "
                    "Remind them it should be 4 numbers only, like 3 5 6 0."
                )
            })
        else:
            system_context_messages.append({
                "role": "system",
                "content": f"REAL-TIME DATABASE CONTEXT: {live_status}. Relay this true tracking data. Do not invent dates."
            })

    elif is_spelling:
        system_context_messages.append({
            "role": "system",
            "content": (
                "The caller is spelling individual letters. Stop them politely and say exactly: "
                "I only need the last 4 digits of your order number, which are numbers only. For example, 3 5 6 0."
            )
        })

    else:
        if any(word in user_text.lower() for word in ["order", "number", "id", "track"]):
            system_context_messages.append({
                "role": "system",
                "content": "The caller is asking about an order. Ask them: Could you please share the last 4 digits of your order number?"
            })

    current_history_turn = {"role": "user", "content": user_text}
    full_messages_payload = system_context_messages + history + [current_history_turn]

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=full_messages_payload,
            max_tokens=150,
            temperature=0.2,
            response_format={"type": "json_object"}  # Forces Groq to return clean JSON structure
        )

        result_json = json.loads(response.choices[0].message.content.strip())
        reply = result_json.get("reply", "How else can I help you today?")
        escalate = result_json.get("escalate", False)

        # Update history with clean text representation
        history.append(current_history_turn)
        history.append({"role": "assistant", "content": reply})

        logger.info(f"[LLM] Agent: {reply[:80]} | Escalated: {escalate}")
        return reply, escalate

    except Exception as e:
        logger.error(f"[LLM] Groq/JSON parsing error: {e}")
        return "I am sorry, I missed that. Could you repeat?", False