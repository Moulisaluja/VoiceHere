"""
Speech-to-Text using Deepgram Nova-2.
Streams mulaw audio from Plivo and returns transcripts in real time.
"""

import json
import logging
import websockets
from config import DEEPGRAM_API_KEY

logger = logging.getLogger(__name__)

DEEPGRAM_STT_URL = (
    "wss://api.deepgram.com/v1/listen"
    "?encoding=mulaw"
    "&sample_rate=8000"
    "&channels=1"
    "&model=nova-2"
    "&punctuate=true"
    "&endpointing=1500"
    "&interim_results=false"
    "&utterance_end_ms=2000"
)

class DeepgramSTT:
    """
    Manages a WebSocket connection to Deepgram for real-time STT.
    One instance per call — created on call start, closed on call end.
    """

    def __init__(self, on_transcript):
        """
        Args:
            on_transcript: async callback function(transcript: str)
                           called every time a final transcript arrives
        """
        self.on_transcript = on_transcript
        self.ws = None

    async def connect(self):
        """Open WebSocket connection to Deepgram."""
        self.ws = await websockets.connect(
            DEEPGRAM_STT_URL,
            extra_headers={"Authorization": f"Token {DEEPGRAM_API_KEY}"}
        )
        logger.info("✓ Deepgram STT connected")

    async def send_audio(self, audio_bytes: bytes):
        """Forward raw mulaw audio bytes to Deepgram."""
        if self.ws:
            try:
                await self.ws.send(audio_bytes)
            except Exception as e:
                logger.error(f"STT send error: {e}")

    async def receive_transcripts(self):
        """
        Listen for transcript messages from Deepgram.
        Calls on_transcript() when a final transcript arrives.
        Run this as a concurrent asyncio task.
        """
        try:
            async for message in self.ws:
                result = json.loads(message)
                transcript = (
                    result.get("channel", {})
                    .get("alternatives", [{}])[0]
                    .get("transcript", "")
                    .strip()
                )
                is_final = result.get("is_final", False)

                if transcript and is_final:
                    logger.info(f"[STT] Caller said: {transcript}")
                    await self.on_transcript(transcript)

        except websockets.exceptions.ConnectionClosed:
            logger.info("Deepgram STT connection closed")
        except Exception as e:
            logger.error(f"STT receive error: {e}")

    async def close(self):
        """Close the Deepgram WebSocket cleanly."""
        if self.ws:
            try:
                await self.ws.close()
                logger.info("Deepgram STT disconnected")
            except Exception:
                pass

