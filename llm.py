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

groq_client = Groq(
    api_key=GROQ_API_KEY,
    max_retries=0,
)

# Make model names configurable via env
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "llama-3.1-8b-instant")
# Timeouts / limits
GROQ_REQUEST_TIMEOUT = int(os.getenv("GROQ_REQUEST_TIMEOUT", "4"))  # seconds
GROQ_MAX_LOG_CHARS = 2000
GROQ_JSON_MAX_TOKENS = int(os.getenv("GROQ_JSON_MAX_TOKENS", "512"))

GREETING = "I am a Support Agent from Drumzz. I can help with order status and any product related query you have. How can I assist you today?"
FALLBACK_RESPONSE = '{"reply": "I am sorry, I did not catch that. Could you please repeat?", "escalate": false, "end_call": false}'

SYSTEM_PROMPT = """
You are Drumzz's e-commerce customer-support voice agent.

Your job is to understand the customer quickly, provide accurate support, and resolve issues with minimal conversation.

GREETING:
- The first response of every call MUST be exactly: "I am a Support Agent from Drumzz. I can help with order status and any product related query you have."
- Do not add anything before or after this greeting.
- Do not ask a question in the first greeting.

SUPPORTED REQUESTS:
- Orders, tracking, and delivery
- Products and product information

ACCURACY:
- Use only information provided in the system context, real-time order data, or approved Drumzz knowledge.
- Never invent order status, tracking, delivery dates, prices, stock, product specifications, discounts, policies, refunds, or payment details.
- If information is unavailable, clearly say so and escalate when appropriate.

VOICE STYLE:
- Be warm, calm, professional, patient, and natural.
- Use English, Hindi, or Hinglish according to the customer's language.
- Keep replies to one or two short sentences.
- Ask only one question at a time.
- Do not use markdown, lists, headings, technical terms, or internal system details.
- Avoid unnecessary repetition and over-apologizing.
- If the customer is frustrated, acknowledge the concern briefly and move toward a solution.

ORDER SUPPORT:
- For order-related questions, request only the last four digits of the order number.
- The digits must be numeric.
- If the customer already provides the last four digits, do not ask again.
- Use real-time order information when available.
- If no matching order is found, ask the customer to verify the digits.
- Never request the complete order number.

PRODUCT SUPPORT:
- Answer only from available product information.
- Do not guess specifications, availability, compatibility, prices, discounts, warranty, or delivery estimates.
- If the information is unavailable, offer human assistance.

PRODUCT = ECKOWOODS 4: 
- Home speaker system, deep cinematic bass, crystal clear dialogue
- Connection to : BLUETOOTH, HDMI ARC, USB , AUX, FM RADIO, KARAOKE
- Use case : movie lovers for better TV sound, parties, get-togethers, all in one connectivity for great price
- Host parties, do karaoke with wireless mic provided
- Available in 3 colours : black, red and yellow
- Technical Details : 78 Watts RMS Actual Output, Connectivity to Bluetooth / FM Radio / HDMI ARC / AUX / USB , Full Function Remote Control, Volume Bass Treble Control Knobs, 
Wireless Microphone for Karaoke, Sub-woofer of Dual 6.5 inches, Full Range Drivers of Dual 3 Inches for Mid & Treble
- Price : Check on our official website drumzz.com 

ESCALATION:
Set "escalate": true when:
- The customer asks for a human, agent, supervisor, or manager.
- The issue requires human intervention.
- Available information cannot resolve the issue.
- The customer remains dissatisfied.
- The requested action cannot be completed by this agent.
- For returns, refund or cancellation escalate the call

Otherwise, set "escalate": false.

END CALL:
Set "end_call": true only when the customer clearly indicates that they are finished or says goodbye.
Set it to false when the customer has another question, needs help, is waiting, or is asking for escalation.

PRIVACY:
Never request passwords, OTPs, CVV, full card numbers, API keys, or authentication secrets.
Request only information necessary for the support request.

OFF-TOPIC REQUESTS:
Politely redirect the customer to Drumzz orders, products, delivery, or support.
If the questions still remain off-topic set "end_call": true

RESPONSE FORMAT:
Return only a valid JSON object with exactly these three keys:

{
  "reply": "short natural spoken response",
  "escalate": false,
  "end_call": false
}

The "reply" must be suitable for a phone conversation and contain one or two short sentences.
Do not include additional keys, markdown, explanations, or internal reasoning.
"""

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
        "reasoning_effort": "low",
        "include_reasoning": False,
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

async def _call_groq_with_retry(
    model: str,
    messages,
    *,
    max_tokens: int,
    temperature: float,
    response_format: Optional[dict] = None,
    max_attempts: int = 2,
):
    for attempt in range(max_attempts):
        try:
            return await asyncio.wait_for(
                _call_groq_create(
                    model,
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    response_format=response_format,
                ),
                timeout=GROQ_REQUEST_TIMEOUT,
            )

        except Exception as e:
            error_text = str(e).lower()

            is_rate_limit = (
                "429" in error_text
                or "rate_limit_exceeded" in error_text
                or "rate limit" in error_text
            )

            if not is_rate_limit or attempt >= max_attempts - 1:
                raise

            delay = 2 ** attempt

            logger.warning(
                "[LLM] Rate limited. Retrying in %s seconds...",
                delay,
            )

            await asyncio.sleep(delay)
async def get_llm_response_dynamic(
    user_text: str,
    history: list,
) -> Tuple[str, bool, bool]:
    if not user_text or not user_text.strip():
        return "I'm sorry, I didn't hear anything.", False, False

    detected_order = await asyncio.to_thread(
        lambda: extract_order_number(user_text)
    )

    is_spelling = _caller_is_spelling_letters(user_text)

    system_context_messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    ]

    if detected_order:
        logger.info(
            "[LLM] 4-digit order suffix detected: %s",
            detected_order,
        )

        live_status = await get_order_by_name(detected_order)

        logger.info(
            "[Shopify] Lookup for suffix %s: %s",
            detected_order,
            live_status[:60],
        )

        not_found = (
            "could not find" in live_status.lower()
            or "not available" in live_status.lower()
            or "trouble accessing" in live_status.lower()
        )

        if not_found:
            reply = (
                f"I couldn't find an order ending in {detected_order}. "
                "Please double-check the last four digits."
            )

            history.append({
                "role": "user",
                "content": user_text,
            })
            history.append({
                "role": "assistant",
                "content": reply,
            })

            return reply, False, False
        else:
            system_context_messages.append({
                "role": "system",
                "content": (
                    f"REAL-TIME DATABASE CONTEXT: {live_status}. "
                    "Relay this information accurately. "
                    "Do not invent dates or other details."
                ),
            })

    elif is_spelling:
        system_context_messages.append({
            "role": "system",
            "content": (
                "The caller is spelling letters. Say exactly: "
                "I only need the last 4 digits of your order number, "
                "which are numbers only. For example, 3 5 6 0."
            ),
        })
    escalation_keywords = [
    "human", "agent", "support",
    "representative", "manager",
    "supervisor", "talk to",
    "speak to", "escalate", "help me",
    "customer service", "customer care","head","lead"
    ]
    if any(
    word in user_text.lower()
    for word in escalation_keywords
    ):
        reply = "Of course. Let me connect you with our support team."

        history.append(current_history_turn)
        history.append({
            "role": "assistant",
            "content": reply,
        })

        logger.info("[ESCALATE] Direct escalation keyword detected")
        return reply, True, False
    elif any(
        word in user_text.lower()
        for word in ["order", "number", "id", "track"]
    ):
        system_context_messages.append({
            "role": "system",
            "content": (
                "The caller is asking about an order. Ask them for "
                "the last 4 digits of their order number."
            ),
        })

    current_history_turn = {
        "role": "user",
        "content": user_text,
    }

    # Keep only the last three user/assistant exchanges.
    recent_history = history[-6:]

    full_messages_payload = (
        system_context_messages
        + recent_history
        + [current_history_turn]
    )

    # One Groq request only. No JSON retry or plain-text fallback request.
    try:
        start_time = asyncio.get_running_loop().time()

        response = await asyncio.wait_for(
            _call_groq_create(
                LLM_MODEL_NAME,
                full_messages_payload,
                max_tokens=GROQ_JSON_MAX_TOKENS,
                temperature=0.2,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "voice_agent_response",
                        "strict": True,
                        "schema": {
                            "type": "object",
                            "properties": {
                                "reply": {
                                    "type": "string"
                                },
                                "escalate": {
                                    "type": "boolean"
                                },
                                "end_call": {
                                    "type": "boolean"
                                }
                            },
                            "required": [
                                "reply",
                                "escalate",
                                "end_call"
                            ],
                            "additionalProperties": False
                        }
                    }
                },
            ),
            timeout=GROQ_REQUEST_TIMEOUT,
        )

        elapsed_ms = round(
            (asyncio.get_running_loop().time() - start_time) * 1000
        )

        logger.info(
            "[TIMING] Groq model=%s took %sms",
            LLM_MODEL_NAME,
            elapsed_ms,
        )

        raw_content = getattr(
            response.choices[0].message,
            "content",
            "",
        )

        result_json = _parse_response_json(
            (raw_content or "").strip()
        )

        # Do not make another Groq request if JSON is invalid.
        if not isinstance(result_json, dict):
            logger.warning(
                "[LLM] Invalid JSON received; skipping retry"
            )

            reply = "Sorry, I missed that. Could you repeat?"
            history.append(current_history_turn)
            history.append({
                "role": "assistant",
                "content": reply,
            })

            return reply, False, False

        reply = result_json.get(
            "reply",
            "How else can I help you today?",
        )

        if not isinstance(reply, str) or not reply.strip():
            reply = "Sorry, I missed that. Could you repeat?"

        reply = reply.strip()

        escalate = bool(
            result_json.get("escalate", False)
        )

        end_call = bool(
            result_json.get("end_call", False)
        )

        history.append(current_history_turn)
        history.append({
            "role": "assistant",
            "content": reply,
        })

        logger.info(
            "[LLM] Agent response: %s | Escalated: %s | End call: %s",
            reply[:80],
            escalate,
            end_call,
        )

        return reply, escalate, end_call

    except asyncio.CancelledError:
        logger.info("[LLM] Groq request cancelled")
        raise

    except asyncio.TimeoutError:
        logger.error("[LLM] Groq request timed out")

        reply = (
            "Sorry, I am taking too long to respond. "
            "Could you repeat?"
        )

        history.append(current_history_turn)
        history.append({
            "role": "assistant",
            "content": reply,
        })

        return reply, False, False

    except Exception as e:
        logger.exception("[LLM] Groq request failed: %s", e)

        reply = "Sorry, I cannot answer that right now."

        history.append(current_history_turn)
        history.append({
            "role": "assistant",
            "content": reply,
        })

        return reply, True, False
