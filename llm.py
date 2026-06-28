from shopify import extract_order_number, get_order_by_name

async def get_llm_response(user_text: str, history: list) -> str:
    """
    Generate agent response using Groq LLM, injecting live Shopify data when needed.
    """
    if not user_text or not user_text.strip():
        return FALLBACK_RESPONSE

    # 1. Look for an order number mentioned by the caller
    detected_order = extract_order_number(user_text)
    system_context_messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if detected_order:
        # Fetch actual status data from your Shopify API pipeline
        live_status = await get_order_by_name(detected_order)
        logger.info(f"[Shopify] Injected Context for #{detected_order}: {live_status[:60]}")
        
        # Inject the live reality directly after the main system prompt instruction window
        system_context_messages.append({
            "role": "system",
            "content": f"REAL-TIME DATABASE CONTEXT: {live_status}. Relay this status info clearly to the caller. Do not make up delivery or tracking data."
        })

    # 2. Append history conversation turns
    # Avoid appending user text prematurely so we can handle fallback safety loops cleanly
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

        # Complete history updates only after a verified transaction call
        history.append(current_history_turn)
        history.append({"role": "assistant", "content": reply})
        
        logger.info(f"[LLM] Agent: {reply[:80]}")
        return reply

    except Exception as e:
        logger.error(f"[LLM] Groq error: {e}")
        return FALLBACK_RESPONSE