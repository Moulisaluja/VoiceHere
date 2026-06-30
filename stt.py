"""
Deepgram Speech-to-Text streaming implementation.
Handles real-time audio forwarding and transcript processing.
"""

import json
import logging
import websockets
from config import DEEPGRAM_API_KEY

logger = logging.getLogger(__name__)

# CRITICAL CONSTANT MATCH: Enforce the exact name 'DEEPGRAM_STT_URL' expected by main/stt loops
DEEPGRAM_STT_URL = (
    "wss://api.deepgram.com/v1/listen"
    "?encoding=mulaw"
    "&sample_rate=8000"
    "&channels=1"
    "&model=nova-2"
    "&language=en-IN"     # Indian English accent profile
    "&smart_format=true"  # Formats numbers cleanly (e.g., '3570')
    "&endpointing=500"
    "&interim_results=false"
)


class DeepgramSTT:
    def __init__(self, on_transcript):
        self.on_transcript = on_transcript
        self.ws = None

    async def connect(self):
        """Opens a persistent secure WebSocket connection directly to Deepgram."""
        headers = {"Authorization": f"Token {DEEPGRAM_API_KEY}"}
        try:
            self.ws = await websockets.connect(DEEPGRAM_STT_URL, extra_headers=headers)
            logger.info("✓ Deepgram STT connected")
        except Exception as e:
            logger.error(f"✗ Deepgram STT connection failed: {e}")
            raise

    async def send_audio(self, chunk: bytes):
        """Forwards raw mulaw audio frames down to Deepgram."""
        if self.ws:
            try:
                await self.ws.send(chunk)
            except Exception as e:
                logger.error(f"[STT] Error sending audio chunk: {e}")

    async def receive_transcripts(self):
        """Asynchronously listens for finalized transcription intervals."""
        if not self.ws:
            return

        try:
            async for message in self.ws:
                data = json.loads(message)
                channel = data.get("channel", {})
                alternatives = channel.get("alternatives", [{}])
                transcript = alternatives[0].get("transcript", "").strip()

                # Only fire callback if it's the final sentence structure chunk
                if data.get("is_final") and transcript:
                    logger.info(f"[STT] Caller said: {transcript}")
                    await self.on_transcript(transcript)

        except Exception as e:
            logger.error(f"[STT] Error receiving transcript stream data: {e}")
        finally:
            logger.info("Deepgram STT disconnected")

    async def close(self):
        """Gracefully tears down the WebSocket layer connection frame."""
        if self.ws:
            try:
                # Send empty closing data block per Deepgram specs
                await self.ws.send(json.dumps({"type": "CloseStream"}))
                await self.ws.close()
            except Exception:
                pass