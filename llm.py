"""
LLM agent using Groq.
Handles conversation history per call and generates voice-appropriate JSON responses.
"""

import os
import re
import json
import logging
import asyncio
from typing import Tuple, Optional

from groq import Groq
from config import GROQ_API_KEY
from shopify import extract_order_number, get_order_by_name

logger = logging.getLogger(__name__)

if not GROQ_API_KEY:
    logger.warning("GROQ_API_KEY is not set; Groq calls will fail until configured.")

groq_client = Groq(api_key=GROQ_API_KEY)

# Make model names configurable via env
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "openai/gpt-oss-120b")
LLM_FALLBACK_MODEL = os.getenv("LLM_FALLBACK_MODEL", "llama-3.1-8b-instant")  # optional fallback

# Timeouts / limits
GROQ_REQUEST_TIMEOUT = int(os.getenv("GROQ_REQUEST_TIMEOUT", "30"))  # seconds
GROQ_MAX_LOG_CHARS = 2000
GROQ_JSON_MAX_TOKENS = int(os.getenv("GROQ_JSON_MAX_TOKENS", "260"))
GROQ_JSON_RETRY_MAX_TOKENS = int(os.getenv("GROQ_JSON_RETRY_MAX_TOKENS", "180"))
GROQ_TEXT_FALLBACK_MAX_TOKENS = int(os.getenv("GROQ_TEXT_FALLBACK_MAX_TOKENS", "90"))
GROQ_TOKEN_HARD_CAP = int(os.getenv("GROQ_TOKEN_HARD_CAP", "512"))
GROQ_HISTORY_MAX_MESSAGES = int(os.getenv("GROQ_HISTORY_MAX_MESSAGES", "12"))
GROQ_USER_TEXT_MAX_CHARS = int(os.getenv("GROQ_USER_TEXT_MAX_CHARS", "600"))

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

STRICT_JSON_RETRY_PROMPT = (
    'Return ONLY compact valid JSON with exactly this schema: {"reply":"string","escalate":false}. '
    "No markdown, no extra keys, and keep reply to one short sentence for a voice call."
)


def _caller_is_spelling_letters(text: str) -> bool:
    tokens = text.lower().split()
    for token in tokens:
        token_clean = token.strip(".,!?")
        if len(token_clean) == 1 and token_clean.isalpha():
            return True
    return False


async def _call_groq_create(
    model: str,
    messages,
    *,
    max_tokens: int,
    temperature: float,
    response_format: Optional[dict] = None,
):
    """
    Run the (blocking) groq create call in a thread to avoid blocking the event loop.
    Returns the raw response object from the Groq client.
    """
    request_kwargs = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if response_format:
        request_kwargs["response_format"] = response_format

    return await asyncio.to_thread(groq_client.chat.completions.create, **request_kwargs)


def _parse_response_json(content_text: str) -> Optional[dict]:
    try:
        return json.loads(content_text)
    except Exception:
        try:
            m = re.search(r"\{.*\}", content_text, re.DOTALL)
            if m:
                return json.loads(m.group(0))
        except Exception:
            return None
    return None


def _is_json_generation_failure(err_text: str) -> bool:
    lowered = err_text.lower()
    return "json_validate_failed" in lowered or "failed to generate json" in lowered


def _bounded_max_tokens(value: int, *, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    parsed = max(32, parsed)
    return min(parsed, GROQ_TOKEN_HARD_CAP)


def _coerce_agent_json(payload: Optional[dict]) -> Optional[dict]:
    if not isinstance(payload, dict):
        return None
    if "reply" not in payload or "escalate" not in payload:
        return None
    reply = payload.get("reply")
    if not isinstance(reply, str):
        return None
    return {
        "reply": reply.strip() or "How else can I help you today?",
        "escalate": bool(payload.get("escalate", False)),
    }


async def get_llm_response_dynamic(user_text: str, history: list) -> Tuple[str, bool]:
    if not user_text or not user_text.strip():
        return "I'm sorry, I didn't hear anything.", False
    user_text = user_text.strip()[:GROQ_USER_TEXT_MAX_CHARS]
    history_for_prompt = history[-GROQ_HISTORY_MAX_MESSAGES:] if GROQ_HISTORY_MAX_MESSAGES > 0 else []

    detected_order = await asyncio.to_thread(lambda: extract_order_number(user_text))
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
    full_messages_payload = system_context_messages + history_for_prompt + [current_history_turn]

    # Try primary model, then fallback on model_not_found
    model_to_try: Optional[str] = LLM_MODEL_NAME
    tried_models = []

    while model_to_try:
        tried_models.append(model_to_try)
        logger.info("Trying Groq model: %r", model_to_try)
        try:
            retry_json_mode = False
            # Run with timeout to avoid indefinite blocking
            try:
                response = await asyncio.wait_for(
                    _call_groq_create(
                        model_to_try,
                        full_messages_payload,
                        max_tokens=_bounded_max_tokens(GROQ_JSON_MAX_TOKENS, default=260),
                        temperature=0.2,
                        response_format={"type": "json_object"},
                    ),
                    timeout=GROQ_REQUEST_TIMEOUT,
                )
            except asyncio.TimeoutError:
                logger.error("[LLM] Groq request timed out for model %s", model_to_try)
                raise
            except asyncio.CancelledError:
                logger.info("[LLM] Request cancelled for model %s", model_to_try)
                raise
            except Exception as json_mode_err:
                err_text = str(json_mode_err)
                if _is_json_generation_failure(err_text):
                    logger.warning("[LLM] JSON mode failed for model %s, retrying with stricter prompt", model_to_try)
                    retry_json_mode = True
                    response = None
                else:
                    raise

            result_json = None
            if response is not None:
                raw_content = getattr(response.choices[0].message, "content", None)
                if raw_content is None:
                    logger.error("[LLM] Unexpected response shape: %s", str(response)[:GROQ_MAX_LOG_CHARS])
                    raise ValueError("Unexpected Groq response shape")
                content_text = raw_content.strip()
                result_json = _parse_response_json(content_text)
                if result_json is None:
                    logger.warning(
                        "[LLM] JSON parse failure for model %s, retrying strict JSON. Raw (truncated): %s",
                        model_to_try,
                        content_text[:GROQ_MAX_LOG_CHARS],
                    )
                    retry_json_mode = True

            if retry_json_mode:
                retry_messages = full_messages_payload + [{"role": "system", "content": STRICT_JSON_RETRY_PROMPT}]
                try:
                    retry_response = await asyncio.wait_for(
                        _call_groq_create(
                            model_to_try,
                            retry_messages,
                            max_tokens=_bounded_max_tokens(GROQ_JSON_RETRY_MAX_TOKENS, default=180),
                            temperature=0.0,
                            response_format={"type": "json_object"},
                        ),
                        timeout=GROQ_REQUEST_TIMEOUT,
                    )
                    retry_raw = getattr(retry_response.choices[0].message, "content", None)
                    retry_text = (retry_raw or "").strip()
                    result_json = _parse_response_json(retry_text)
                    if result_json is None:
                        logger.warning(
                            "[LLM] Strict JSON retry also malformed for model %s. Falling back to plain text.",
                            model_to_try,
                        )
                except asyncio.CancelledError:
                    logger.info("[LLM] Strict JSON retry cancelled for model %s", model_to_try)
                    raise
                except Exception as retry_err:
                    logger.warning("[LLM] Strict JSON retry failed for model %s: %s", model_to_try, retry_err)

            if result_json is None:
                try:
                    fallback_response = await asyncio.wait_for(
                        _call_groq_create(
                            model_to_try,
                            full_messages_payload
                            + [{
                                "role": "system",
                                "content": "Reply in one short sentence for a live voice call. No markdown.",
                            }],
                            max_tokens=_bounded_max_tokens(GROQ_TEXT_FALLBACK_MAX_TOKENS, default=90),
                            temperature=0.1,
                            response_format=None,
                        ),
                        timeout=GROQ_REQUEST_TIMEOUT,
                    )
                    fallback_raw = getattr(fallback_response.choices[0].message, "content", None)
                    fallback_text = (fallback_raw or "").strip() or "I am sorry, I missed that. Could you repeat?"
                    history.append(current_history_turn)
                    history.append({"role": "assistant", "content": fallback_text})
                    logger.info("[LLM] Using plain-text fallback response for model %s", model_to_try)
                    return fallback_text, False
                except asyncio.CancelledError:
                    logger.info("[LLM] Plain-text fallback cancelled for model %s", model_to_try)
                    raise
                except Exception as fallback_err:
                    logger.warning("[LLM] Plain-text fallback failed for model %s: %s", model_to_try, fallback_err)
                    history.append(current_history_turn)
                    history.append({"role": "assistant", "content": "I am sorry, I missed that. Could you repeat?"})
                    return "I am sorry, I missed that. Could you repeat?", False

            normalized_json = _coerce_agent_json(result_json)
            if normalized_json is None:
                logger.warning("[LLM] Invalid JSON schema from model %s; using safe fallback text", model_to_try)
                reply = "I am sorry, I missed that. Could you repeat?"
                escalate = False
            else:
                reply = normalized_json["reply"]
                escalate = normalized_json["escalate"]

            # Update history
            history.append(current_history_turn)
            history.append({"role": "assistant", "content": reply})

            logger.info(f"[LLM] Agent (model={model_to_try}): {reply[:80]} | Escalated: {escalate}")
            return reply, escalate

        except asyncio.CancelledError:
            logger.info("[LLM] Cancelled while processing model %s", model_to_try)
            raise
        except Exception as e:
            # Try to extract provider response body (if present) and log truncated
            body_text = None
            try:
                resp = getattr(e, "response", None)
                # groq client exceptions may or may not have response/text attributes
                body_text = getattr(resp, "text", None) or getattr(resp, "body", None)
            except Exception:
                body_text = None

            err_text = str(e)
            if body_text:
                # include trimmed provider body for diagnosis
                logger.error("[LLM] Error calling model %s: %s; provider body (truncated): %s",
                             model_to_try, err_text, str(body_text)[:GROQ_MAX_LOG_CHARS])
                err_text_lower = (str(body_text) + err_text).lower()
            else:
                logger.error("[LLM] Error calling model %s: %s", model_to_try, err_text)
                err_text_lower = err_text.lower()

            # If it's a model not found error, try fallback model if provided and not tried yet
            if ("model_not_found" in err_text_lower or "does not exist" in err_text_lower or "model not found" in err_text_lower) and LLM_FALLBACK_MODEL and LLM_FALLBACK_MODEL not in tried_models:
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