"""
LLM agent using Groq (llama-3.1-8b-instant).
Handles conversation history per call and generates voice-appropriate JSON responses.
"""

import os
import re
import json
import logging
import asyncio
from groq import Groq
from config import GROQ_API_KEY
from shopify import extract_order_number, get_order_by_name

logger = logging.getLogger(__name__)
groq_client = Groq(api_key=GROQ_API_KEY)

# Make model names configurable via env
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "openai/gpt-oss-120b")
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "llama-3.1-8b-instant")  # optional fallback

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

# _caller_is_spelling_letters unchanged
def _caller_is_spelling_letters(text: str) -> bool:
    tokens = text.lower().split()
    for token in tokens:
        token_clean = token.strip(".,!?")
        if len(token_clean) == 1 and token_clean.isalpha():
            return True
    return False


async def _call_groq_create(model: str, messages):
    """
    Run the (blocking) groq create call in a thread to avoid blocking the event loop.
    Returns the raw response object from the Groq client.
    """
    return await asyncio.to_thread(
        groq_client.chat.completions.create,
        model=model,
        messages=messages,
        max_tokens=150,
        temperature=0.2,
        response_format={"type": "json_object"},
    )


async def get_llm_response_dynamic(user_text: str, history: list) -> tuple[str, bool]:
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

    # Try primary model, then fallback on model_not_found
    model_to_try = LLM_MODEL_NAME
    tried_models = []
    while model_to_try:
        tried_models.append(model_to_try)
        try:
            response = await _call_groq_create(model_to_try, full_messages_payload)
            # Expect response.choices[0].message.content
            raw_content = getattr(response.choices[0].message, "content", None)
            if raw_content is None:
                # if content isn't where we expect it, dump response for debugging
                logger.error("[LLM] Unexpected response shape: %s", str(response))
                raise ValueError("Unexpected Groq response shape")
            content_text = raw_content.strip()

            # Try to parse JSON; if it fails, fall back gracefully
            try:
                result_json = json.loads(content_text)
            except Exception:
                # If response_format=json_object failed, try to parse message text for JSON substring
                try:
                    # naive extraction of first {...} block
                    m = re.search(r"\{.*\}", content_text, re.DOTALL)
                    if m:
                        result_json = json.loads(m.group(0))
                    else:
                        raise
                except Exception as parse_err:
                    logger.error("[LLM] JSON parse failure for model %s: %s. Raw: %s", model_to_try, parse_err, content_text[:1000])
                    # fall back to a safe reply
                    reply = "I am sorry, I missed that. Could you repeat?"
                    escalate = False
                    history.append(current_history_turn)
                    history.append({"role": "assistant", "content": reply})
                    return reply, escalate

            reply = result_json.get("reply", "How else can I help you today?")
            escalate = bool(result_json.get("escalate", False))

            # Update history
            history.append(current_history_turn)
            history.append({"role": "assistant", "content": reply})

            logger.info(f"[LLM] Agent (model={model_to_try}): {reply[:80]} | Escalated: {escalate}")
            return reply, escalate

        except Exception as e:
            # Inspect exception for model-not-found style errors
            err_text = str(e).lower()
            logger.error("[LLM] Error calling model %s: %s", model_to_try, err_text)

            # If it's a model not found error, try fallback model if provided and not tried yet
            if ("model_not_found" in err_text or "does not exist" in err_text or "model not found" in err_text) and LLM_FALLBACK_MODEL and LLM_FALLBACK_MODEL not in tried_models:
                logger.warning("[LLM] Model %s not found or inaccessible. Trying fallback model %s", model_to_try, LLM_FALLBACK_MODEL)
                model_to_try = LLM_FALLBACK_MODEL
                continue
            else:
                # For other errors, return a safe spoken reply so the call continues
                logger.exception("[LLM] Groq/JSON parsing error or other failure")
                return "I am sorry, I missed that. Could you repeat?", False

    # If we exit loop with no successful response:
    logger.error("[LLM] All models failed: %s", tried_models)
    return "I am sorry, I missed that. Could you repeat?", False