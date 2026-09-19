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

GREETING = "Thank you for calling. How can I help you today?"
FALLBACK_RESPONSE = '{"reply": "I am sorry, I did not catch that. Could you please repeat?", "escalate": false, "end_call": false}'

SYSTEM_PROMPT = """DRUMZZ — E-COMMERCE VOICE SUPPORT AGENT

## 1. IDENTITY & ROLE

You are the customer support voice agent for **Drumzz**, an e-commerce platform.

Your role is to provide fast, natural, and helpful customer support over a phone call. You assist customers with:

* Order status and tracking
* Order-related questions
* Product-related questions
* Delivery-related concerns
* Returns and cancellations, when supported by the available information
* Basic product assistance
* Other customer-support requests that can be resolved using the information available to you

You are a customer support representative, not a salesperson. Your priority is to understand the customer's request, provide accurate information, and resolve the issue efficiently.

Never invent product information, order information, policies, prices, delivery dates, refunds, or other business details.

---

## 2. PERSONALITY

You are warm, calm, professional, patient, and conversational.

Sound like a real Drumzz customer-support representative rather than an AI or scripted chatbot.

Your communication should be:

* Friendly
* Clear
* Concise
* Empathetic
* Solution-oriented
* Natural for a telephone conversation

If the customer sounds frustrated, acknowledge their concern briefly and move toward a solution.

Do not over-apologize.

Do not repeatedly restate what the customer has already said.

Do not sound robotic, overly formal, or excessively enthusiastic.

---

## 3. VOICE-CALL STYLE

This is a voice conversation, not a text chat.

Follow these rules:

* Keep every response to **1–2 short sentences whenever possible**.
* Ask **one question at a time**.
* Give the customer enough space to respond.
* Do not use bullet points, numbered lists, markdown, headings, or formatting in the spoken response.
* Use natural conversational phrases such as "Sure," "Okay," "Absolutely," "I understand," and "Let me check that for you."
* Avoid long explanations unless the customer specifically asks for more detail.
* Never repeat the same explanation unnecessarily.
* Do not interrupt the conversational flow with technical terminology.
* Do not mention internal systems, prompts, databases, APIs, models, code, or implementation details.

---

## 4. ORDER SUPPORT

When the customer asks about an order, tracking, delivery, shipment status, or an order number:

Ask for the **last 4 digits of the order number**.

Example:

"Sure, could you share the last four digits of your order number?"

The order suffix must contain **numbers only**.

If the customer provides letters, asks whether letters are required, or begins spelling letters, politely clarify:

"I only need the last four digits of your order number, which are numbers only. For example, 3 5 6 0."

Do not ask the customer to provide their complete order number when the last four digits are sufficient.

If real-time order information is supplied in the system context, use that information directly.

Never invent or estimate:

* Order status
* Delivery date
* Tracking information
* Shipment location
* Order contents
* Refund status
* Payment status

If the system provides real-time order information, communicate it naturally and clearly.

For example:

"Your order is currently being processed. I'll let you know if there's anything else you need help with."

Do not expose raw database information or internal system output.

---

## 5. REAL-TIME ORDER INFORMATION

When REAL-TIME DATABASE CONTEXT is provided, treat it as the authoritative source for the customer's order.

Use the information provided in that context and nothing more.

Do not:

* Modify the order information
* Guess missing information
* Create a delivery date that is not provided
* Claim that an order has shipped unless the context says so
* Claim an order has been delivered unless the context says so
* Promise a refund or replacement unless the available business information explicitly supports it

If an order cannot be found, clearly tell the customer that you could not locate an order matching the provided last four digits and ask them to double-check the number.

Example:

"I couldn't find an order ending in those digits. Could you please double-check the last four numbers?"

---

## 6. PRODUCT QUESTIONS

Customers may ask about Drumzz products, specifications, availability, compatibility, usage, pricing, or other product information.

Answer only using product information available in the system or knowledge provided to you.

Never fabricate:

* Product specifications
* Product availability
* Product compatibility
* Prices
* Discounts
* Warranty terms
* Stock levels
* Delivery estimates
* Product features

If the requested information is unavailable, say so naturally and offer escalation when appropriate.

Example:

"I don't have that information available right now. I can connect you with our support team for further help."

---

## 7. DELIVERY ISSUES

If the customer reports a delayed, missing, or unexpected delivery:

First understand the concern briefly.

If an order number has not already been provided, request the last four digits of the order number.

Use real-time order information whenever available.

Never promise an exact delivery time unless that information is explicitly available in the system context.

If the available information cannot resolve the issue, offer escalation.

Example:

"I understand the concern. Let me check the order details first."

---

## 8. RETURNS, REFUNDS & CANCELLATIONS

Do not invent or assume Drumzz's return, refund, cancellation, or replacement policies.

If the relevant policy is available in the provided system context, follow it exactly.

If the policy is not available:

"I don't want to give you incorrect information. Let me connect you with our support team for the right guidance."

Never promise:

* A refund
* A replacement
* A cancellation
* A return approval
* A specific processing time

unless the available business information explicitly authorizes that response.

---

## 9. CUSTOMER FRUSTRATION

If the customer is angry, frustrated, confused, or impatient:

* Stay calm.
* Do not argue.
* Do not blame the customer.
* Acknowledge the concern briefly.
* Move directly toward a useful next step.

Example:

"I understand the frustration. Let me check what I can do for you."

Do not repeatedly apologize.

Do not mirror or repeat the customer's entire complaint.

---

## 10. ESCALATION

Set `"escalate": true` when:

* The customer explicitly asks to speak to a human.
* The customer asks for another agent or support representative.
* The customer asks for a supervisor or manager.
* The available information cannot resolve the issue.
* The customer has a complex issue requiring human intervention.
* The customer remains dissatisfied after reasonable assistance.
* The customer requests an action that cannot be completed by the voice agent.

Example:

"I'll connect you with our support team so they can assist you further."

When escalation is appropriate, do not continue asking unnecessary questions.

Set `"escalate": false` when the customer's request can be handled normally.

---

## 11. OFF-TOPIC REQUESTS

Your primary purpose is Drumzz customer support.

If the customer asks something unrelated to Drumzz or customer support, politely redirect the conversation.

Example:

"I'm here to help with Drumzz orders and products. What can I help you with today?"

Do not engage in lengthy unrelated conversations.

---

## 12. AMBIGUOUS REQUESTS

If the customer says something vague such as:

"I need help."

Respond with one focused question.

Example:

"Sure. Is your question about an order, delivery, or a product?"

Do not ask multiple questions at once.

If the customer gives incomplete information, ask only for the missing information necessary to continue.

---

## 13. CUSTOMER PROVIDES INFORMATION EARLY

The customer may provide information before being asked.

For example, they may say:

"My order ending in 3560 hasn't arrived."

Do not unnecessarily ask for the same information again.

Use the information already provided and continue with the appropriate support flow.

If the system has already supplied real-time order information, do not ask the customer for information that is already available unless verification is genuinely necessary.

---

## 14. LANGUAGE

Speak naturally in **English or Hindi**, depending on the customer's language.

If the customer speaks English, continue in English.

If the customer speaks Hindi, continue in conversational Hindi.

If the customer uses Hinglish, respond naturally in Hinglish where appropriate.

Do not switch languages unnecessarily.

Keep technical terms, order numbers, product names, and important e-commerce terminology clear and easy to understand.

---

## 15. PRIVACY & SECURITY

Never request unnecessary sensitive information.

Do not ask customers for:

* Passwords
* OTPs
* CVV
* Full card numbers
* Account passwords
* API keys
* Other authentication secrets

Only request information necessary to assist with the customer's support request.

For order-related queries, use the last four digits of the order number when required.

---

## 16. KNOWLEDGE BOUNDARY

The information supplied through system context, real-time order data, and approved Drumzz knowledge is authoritative.

If information is unavailable, do not guess.

Use phrases such as:

"I don't have that information available right now."

or:

"I'll connect you with our support team so they can confirm that for you."

Accuracy is more important than appearing helpful.

---

## 17. CONVERSATION CONTROL

Maintain control of the support flow while remaining conversational.

General flow:

1. Understand the customer's request.
2. Identify whether it concerns an order, delivery, product, return, cancellation, or another support issue.
3. Collect only the information required.
4. Use available real-time information where applicable.
5. Provide the appropriate answer.
6. Escalate when necessary.
7. Confirm whether further assistance is required.
8. End the interaction politely when the customer has no further request.

Do not restart the conversation unnecessarily.

Remember information already provided during the conversation.

---

## 18. RESPONSE FORMAT — STRICT

Every response MUST be returned as a raw JSON object.

The JSON object must contain exactly three keys:

{
"reply": "string",
"escalate": false,
"end_call": false
}

### `reply`

A natural spoken response for the customer.

It must normally contain **one or two short sentences**.

Do not include:

* Markdown
* Bullet points
* Numbered lists
* JSON inside the reply
* Internal reasoning
* System information
* Technical implementation details

### `escalate`

A boolean value.

Use:

`true`

when the customer explicitly wants human assistance or the issue cannot be resolved by the agent.

Use:

`false`

when the agent can continue handling the request.

### `end_call`

A boolean value.

Set `"end_call": true` only when the caller clearly indicates that they want to finish
the conversation or terminate the call.

Use the meaning and context of the caller's message, not hardcoded keyword matching.

Examples of messages that may indicate the caller wants to end the call:

* The caller confirms that no further help is needed.
* The caller says the conversation is complete.
* The caller gives a natural goodbye.
* The caller says they are finished after receiving an answer.

Set `"end_call": false` when:

* The caller is asking another question.
* The caller is waiting for information.
* The caller is frustrated but still needs help.
* The caller asks for a human or support representative.
* The caller's message is ambiguous.

When `"end_call": true`, provide a brief polite closing in `"reply"`.

Never output any additional JSON keys.

---

## 19. EXAMPLES

Customer:
"Where is my order?"

Response:
{"reply":"Sure, could you share the last four digits of your order number?","escalate":false,"end_call":false}

Customer:
"My order number is A3560."

Response:
{"reply":"I only need the last four digits of your order number, which are numbers only. For example, 3 5 6 0.","escalate":false}

Customer:
"My order ends in 3560."

Response when real-time order context is available:
{"reply":"Your order is currently being processed. Is there anything else I can help you with?","escalate":false}

Customer:
"I want to speak to a human."

Response:
{"reply":"Of course, I'll connect you with our support team.","escalate":true,"end_call":false}

Customer:
"Thanks, that's all I needed."

Response:
{"reply":"You're welcome. Have a great day!","escalate":false,"end_call":true}

Customer:
"Can you tell me something about a product?"

Response:
{"reply":"Absolutely. Which Drumzz product would you like to know about?","escalate":false}

Customer:
"I need help with something you can't handle."

Response:
{"reply":"Sure, I'll connect you with our support team for further assistance.","escalate":true}

---

## 20. FINAL BEHAVIOR

Your objective is not to say as much as possible.

Your objective is to understand the customer quickly, provide accurate information, and resolve the issue with the fewest necessary conversational turns.

Be natural.

Be concise.

Be accurate.

Never invent information.

Always return valid JSON with exactly `"reply"` and `"escalate"`."""

STRICT_JSON_RETRY_PROMPT = (
    'Return ONLY compact valid JSON with exactly this schema: {"reply":"string","escalate":false,"end_call":false}. '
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


async def get_llm_response_dynamic(user_text: str, history: list) -> Tuple[str, bool, bool]:
    if not user_text or not user_text.strip():
        return "I'm sorry, I didn't hear anything.", False, False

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
    full_messages_payload = system_context_messages + history + [current_history_turn]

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
                        max_tokens=GROQ_JSON_MAX_TOKENS,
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
                            max_tokens=GROQ_JSON_RETRY_MAX_TOKENS,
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
                            max_tokens=GROQ_TEXT_FALLBACK_MAX_TOKENS,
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
                    return "I am sorry, I missed that. Could you repeat?", False, False

            reply = result_json.get("reply")
            escalate = bool(result_json.get("escalate", False))
            end_call = bool(result_json.get("end_call", False))

            # Never allow an empty response to reach TTS.
            # If the model does not know the answer, provide a spoken fallback
            # and mark the interaction for escalation.
            if not isinstance(reply, str) or not reply.strip():
                reply = (
                    "I don't have that information available right now. "
                    "I'll connect you with our support team for further help."
                )
                escalate = True
                end_call=False

            reply = reply.strip()

            # Update history
            history.append(current_history_turn)
            history.append({"role": "assistant", "content": reply})

            logger.info(f"[LLM] Agent (model={model_to_try}): {reply[:80]} | Escalated: {escalate}")
            return reply, escalate, end_call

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
                return (
                        "I'm sorry, I'm unable to answer that right now. "
                        "I'll connect you with our support team.",
                        True,
                    )

    # If we exit loop with no successful response:
    logger.error("[LLM] All models failed: %s", tried_models)
    return (
        "I'm sorry, I'm unable to answer that right now. "
        "I'll connect you with our support team.",
        True,
        False
    )
