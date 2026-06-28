"""
Text-to-Speech using Deepgram Aura.
Converts agent response text to mulaw audio bytes.
"""

import logging
import httpx
from collections import OrderedDict
from config import DEEPGRAM_API_KEY

logger = logging.getLogger(__name__)

DEEPGRAM_TTS_BASE_URL = "https://api.deepgram.com/v1/speak"

_TTS_CACHE: OrderedDict = OrderedDict()
MAX_CACHE_SIZE = 50

# 500ms of mulaw silence
MULAW_SILENCE = bytes([0xFF] * 4000)


async def text_to_speech(text: str) -> bytes:
    """
    Convert text to raw, headerless mulaw audio bytes via Deepgram TTS.
    """
    if not text or not text.strip():
        return MULAW_SILENCE

    if text in _TTS_CACHE:
        _TTS_CACHE.move_to_end(text)
        logger.info(f"[TTS] Cache hit for: {text[:40]}")
        return _TTS_CACHE[text]

    params = {
        "model": "aura-asteria-en",
        "encoding": "mulaw",
        "sample_rate": "8000"
    }

    try:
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
                logger.error(f"[TTS] Deepgram error {response.status_code}: {response.text[:100]}")
                return MULAW_SILENCE

            audio_payload = response.content

            if not audio_payload:
                return MULAW_SILENCE

            # STRIP WAV HEADER: Deepgram returns a standard RIFF/WAV container.
            # We look for the 'data' subchunk to find where the raw audio frames begin.
            header_offset = audio_payload.find(b'data')
            if header_offset != -1:
                # The data subchunk header structure is 4 bytes for "data" + 4 bytes for size = 8 bytes
                raw_audio_bytes = audio_payload[header_offset + 8:]
            else:
                # Fallback if standard header layout is modified or absent
                raw_audio_bytes = audio_payload

            # Cache the clean raw audio data
            if len(_TTS_CACHE) >= MAX_CACHE_SIZE:
                _TTS_CACHE.popitem(last=False)
            _TTS_CACHE[text] = raw_audio_bytes
            _TTS_CACHE.move_to_end(text)

            logger.info(f"[TTS] Generated {len(raw_audio_bytes)} raw bytes for: {text[:40]}")
            return raw_audio_bytes

    except Exception as e:
        logger.error(f"[TTS] Unexpected error: {e}")
        return MULAW_SILENCE