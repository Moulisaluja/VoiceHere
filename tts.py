"""
Text-to-Speech using Sarvam AI Bulbul v3.
Returns raw mulaw audio bytes at 8000Hz for Plivo WebSocket compatibility.
"""

import base64
import logging
import httpx
import os
import time
from collections import OrderedDict
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

load_dotenv()

# Pull from the environment variables
api_key = os.environ.get("SARVAM_API_KEY")
if not api_key:
    logger.warning("SARVAM_API_KEY is missing from environment variables!")

SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"

# Cache for repeated phrases (greeting etc.)
_TTS_CACHE: OrderedDict = OrderedDict()
MAX_CACHE_SIZE = 50

# 500ms of mulaw silence at 8000Hz
MULAW_SILENCE = bytes([0xFF] * 4000)


async def text_to_speech(text: str) -> bytes:
    """
    Convert text to mulaw audio bytes using Sarvam Bulbul v3.

    Args:
        text: Text to synthesize (max 2500 chars for bulbul:v3)

    Returns:
        Raw mulaw bytes at 8000Hz for Plivo, or silence on error
    """
    if not text or not text.strip():
        return MULAW_SILENCE

    # FIX: Reference 'api_key' instead of 'SARVAM_API_KEY' to prevent NameError
    if not api_key:
        logger.error("[TTS] SARVAM_API_KEY not set")
        return MULAW_SILENCE

    # Return cached audio if available
    cache_key = text.strip()
    if cache_key in _TTS_CACHE:
        _TTS_CACHE.move_to_end(cache_key)
        logger.info(f"[TTS] Cache hit: {text[:40]}")
        return _TTS_CACHE[cache_key]

    try:
        start_time = time.perf_counter()

        async with httpx.AsyncClient(timeout=15.0) as http_client:
            response = await http_client.post(
                SARVAM_TTS_URL,
                headers={
                    "api-subscription-key": api_key,
                    "Content-Type": "application/json"
                },
                json={
                    "text": text,
                    "language_code": "hi-IN",   # Hinglish — handles English+Hindi mixing
                    "model": "bulbul:v3",
                    "speaker": "ritu",           # Female voice, natural Indian accent
                    "speech_sample_rate": 8000,  # FIX: Pull 8000Hz natively from engine
                    "pace": 1.0,                # Slightly slower than default for clarity
                    "temperature": 0.2,          # Stable output, less variation
                    "output_audio_codec": "mulaw" # FIX: Engine sends headerless mulaw directly
                }
            )
            elapsed_ms = round(
                (time.perf_counter() - start_time) * 1000
            )

            logger.info("[TIMING] Sarvam TTS took %sms", elapsed_ms)

            if response.status_code != 200:
                logger.error(f"[TTS] Sarvam error {response.status_code}: {response.text[:100]}")
                return MULAW_SILENCE

            data = response.json()
            audios = data.get("audios", [])

            if not audios:
                logger.error("[TTS] No audio in Sarvam response")
                return MULAW_SILENCE

            # Sarvam returns a raw base64 mulaw string array when output_audio_codec="mulaw"
            combined_base64 = "".join(audios)
            mulaw_bytes = base64.b64decode(combined_base64)

            if not mulaw_bytes:
                logger.warning("[TTS] Empty audio from Sarvam")
                return MULAW_SILENCE

            logger.info(f"[TTS] Generated {len(mulaw_bytes)} native mulaw bytes for: {text[:40]}")

            # Cache the result
            if len(_TTS_CACHE) >= MAX_CACHE_SIZE:
                _TTS_CACHE.popitem(last=False)
            _TTS_CACHE[cache_key] = mulaw_bytes
            _TTS_CACHE.move_to_end(cache_key)

            return mulaw_bytes

    except httpx.TimeoutException:
        logger.error("[TTS] Sarvam request timed out")
        return MULAW_SILENCE
    except Exception as e:
        logger.error(f"[TTS] Unexpected error: {e}")
        return MULAW_SILENCE