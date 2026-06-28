"""
LLM agent using Groq (llama-3.1-8b-instant).
Handles conversation history per call and generates voice-appropriate responses.
"""

import logging
from groq import Groq
from config import GROQ_API_KEY

logger = logging.getLogger(__name__)

groq_client = Groq(api_key=GROQ_API_KEY)

SYSTEM_PROMPT = """You are a customer support voice agent for an Indian electronics retailer.
You help callers with order status, product questions, returns, and basic technical support.

Strict rules you must follow:
- Every response must be 1-2 sentences maximum. This is a phone call, not a chat.
- Speak naturally. No bullet points, no numbered lists, no markdown formatting.
- If the caller asks for order status, ask them: "Could you please share your order number?"
- If the caller mentions a product by name, answer based only on information provided
  to you in the conversation context. Do not invent specifications or prices.
- If you cannot resolve the issue, say exactly:
  "Let me connect you to our support team, please hold for a moment."
- Never say you are an AI unless directly asked.
- If directly asked if you are an AI or a bot, say:
  "I am a virtual assistant here to help you. How can I assist?"
- Always be polite and patient, even if the caller repeats themselves.
- Never make up order details, prices, or product specifications."""

GREETING = "Thank you for calling. How can I help you today?"

ESCALATION_KEYWORDS = [
    "agent", "human", "transfer", "speak to someone",
    "real person", "representative", "manager"
]

FALLBACK_RESPONSE = "I am sorry, I did not catch that. Could you please repeat?"


def is_escalation_request(text: str) -> bool:
    """Check if caller is asking to speak to a human."""
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in ESCALATION_KEYWORDS)


async def get_llm_response(user_text: str, history: list) -> str:
    """
    Generate agent response using Groq LLM.

    Args:
        user_text: What the caller just said (transcript from STT)
        history: Conversation history for this call (list of role/content dicts)
                 Modified in place — appends user message and assistant reply

    Returns:
        Agent response text to be spoken via TTS
    """
    if not user_text or not user_text.strip():
        return FALLBACK_RESPONSE

    # Append caller's message to history
    history.append({"role": "user", "content": user_text})

    try:
        response = groq_client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT}
            ] + history,
            max_tokens=120,
            temperature=0.4
        )

        reply = response.choices[0].message.content.strip()

        if not reply:
            reply = FALLBACK_RESPONSE

        # Append agent reply to history
        history.append({"role": "assistant", "content": reply})
        logger.info(f"[LLM] Agent: {reply[:80]}")
        return reply

    except Exception as e:
        logger.error(f"[LLM] Groq error: {e}")
        # Don't append failed response to history
        history.pop()  # remove the user message we just added
        return FALLBACK_RESPONSE
