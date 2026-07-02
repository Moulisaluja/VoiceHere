"""
Deepgram Speech-to-Text streaming implementation.
Handles real-time audio forwarding and transcript processing.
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
    "&model=nova-3"          # was nova-2
    "&language=multi"        # was en — enables Hindi/English codeswitching
    "&punctuate=true"
    "&numerals=true"
    "&endpointing=3000"
    "&interim_results=false"
    "&vad_events=true"       # new — enables SpeechStarted for barge-in
)

class DeepgramSTT:
    def __init__(self, on_transcript, on_speech_started):
        self.on_transcript = on_transcript
        self.on_speech_started = on_speech_started
        self.ws = None

    async def connect(self):
        """Opens a persistent WebSocket connection to Deepgram."""
        headers = {"Authorization": f"Token {DEEPGRAM_API_KEY}"}
        try:
            self.ws = await websockets.connect(
                DEEPGRAM_STT_URL,
                extra_headers=headers
            )
            logger.info("✓ Deepgram STT connected")
        except Exception as e:
            logger.error(f"✗ Deepgram STT connection failed: {e}")
            raise

    async def send_audio(self, chunk: bytes):
        """Forward raw mulaw audio bytes to Deepgram."""
        if self.ws:
            try:
                await self.ws.send(chunk)
            except Exception as e:
                logger.error(f"[STT] Error sending audio: {e}")

    async def receive_transcripts(self):
        """Listen for final transcripts from Deepgram and fire callback."""
        if not self.ws:
            return

        try:
            async for message in self.ws:
                data = json.loads(message)
                if data.get("type") == "SpeechStarted":
                    await self.on_speech_started()   # new callback, fires barge-in
                    continue
                
                transcript = (
                    data.get("channel", {})
                    .get("alternatives", [{}])[0]
                    .get("transcript", "")
                    .strip()
                )

                if data.get("is_final") and transcript:
                    logger.info(f"[STT] Caller said: {transcript}")
                    await self.on_transcript(transcript)

        except websockets.exceptions.ConnectionClosed:
            logger.info("Deepgram STT connection closed")
        except Exception as e:
            logger.error(f"[STT] Error in transcript stream: {e}")
        finally:
            logger.info("Deepgram STT disconnected")

    async def close(self):
        """Close the Deepgram WebSocket cleanly."""
        if self.ws:
            try:
                await self.ws.close()
            except Exception:
                pass