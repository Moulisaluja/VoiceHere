"""
Text-to-Speech using Deepgram Aura.
Converts agent response text to mulaw audio bytes.
"""

import logging
import httpx
from collections import OrderedDict
from config import DEEPGRAM_API_KEY

logger = logging.getLogger(__name__)

# Keep the base domain completely untouched and isolated from query params
DEEPGRAM_TTS_BASE_URL = "https://api.speech.deepgram.com/v1/speak"

# Simple cache for repeated phrases (e.g. greeting)
_TTS_CACHE: OrderedDict = OrderedDict()
MAX_CACHE_SIZE = 50

# 500ms of mulaw silence (8000 bytes/sec × 0.5)
MULAW_SILENCE = bytes([0xFF] * 4000)


async def text_to_speech(text: str) -> bytes:
    """
    Convert text to mulaw audio bytes via Deepgram TTS.
    """
    if not text or not text.strip():
        return MULAW_SILENCE

    # Return cached audio if available
    if text in _TTS_CACHE:
        _TTS_CACHE.move_to_end(text)
        logger.info(f"[TTS] Cache hit for: {text[:40]}")
        return _TTS_CACHE[text]

    # Explicitly separate parameters to assist internal HTTP client parser layout
    params = {
        "model": "aura-asteria-en",
        "encoding": "mulaw",
        "sample_rate": "8000"
    }

    try:
        # Build standard system pool transport to avoid complex Docker/Nixpacks DNS loops
        transport = httpx.AsyncHTTPTransport(local_address="0.0.0.0")
        
        async with httpx.AsyncClient(transport=transport, timeout=15.0) as client:
            response = await client.post(
                DEEPGRAM_TTS_BASE_URL,
                params=params,
                headers={
                    "Authorization": f"Token {DEEPGRAM_API_KEY}",
                    "Content-Type": "application/json"
                },
                json={"text": text}
            )

            if response.status_code != 200:
                logger.error(
                    f"[TTS] Deepgram error {response.status_code}: {response.text[:100]}"
                )
                return MULAW_SILENCE

            audio_bytes = response.content

            if not audio_bytes:
                logger.warning("[TTS] Empty audio returned from Deepgram")
                return MULAW_SILENCE

            # Cache the result
            if len(_TTS_CACHE) >= MAX_CACHE_SIZE:
                _TTS_CACHE.popitem(last=False)  # evict oldest
            _TTS_CACHE[text] = audio_bytes
            _TTS_CACHE.move_to_end(text)

            logger.info(f"[TTS] Generated {len(audio_bytes)} bytes for: {text[:40]}")
            return audio_bytes

    except httpx.TimeoutException:
        logger.error("[TTS] Deepgram request timed out")
        return MULAW_SILENCE
    except Exception as e:
        logger.error(f"[TTS] Unexpected error: {e}")
        return MULAW_SILENCE