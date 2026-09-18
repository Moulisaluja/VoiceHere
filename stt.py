import os  # ← Add this import at the top
import asyncio
import base64
import logging
from typing import Callable, Awaitable
from sarvamai import AsyncSarvamAI, RealtimeAudioInput, RealtimeEnd

logger = logging.getLogger(__name__)

class SarvamSTT:
    def __init__(self, on_transcript: Callable[[str], Awaitable[None]], on_speech_started: Callable[[], Awaitable[None]]):
        self.on_transcript = on_transcript
        self.on_speech_started = on_speech_started
        
        # FIX: Read directly from the environment variables instead of using the broken config helper
        self.api_key = os.environ.get("SARVAM_API_KEY")
        
        if not self.api_key:
            raise ValueError("SARVAM_API_KEY is missing from environment/config")
            
        self.client = AsyncSarvamAI(api_subscription_key=self.api_key)
        self.ws_connection = None
        self._receive_task = None
        self._is_connected = False


    async def connect(self):
        """
        Establishes a persistent real-time streaming connection to Sarvam AI.
        """
        try:
            # Connect to Sarvam's realtime streaming endpoint using Saaras models
            self.ws_connection = await self.client.speech_to_text_realtime_streaming.connect(
                language_code="en-IN",  # Can change to "hi-IN", etc., for Indian languages
                stream_type="fast"
            ).__aenter__()
            
            self._is_connected = True
            logger.info("✓ Connected to Sarvam STT Realtime Streaming Channel")
            
            # Start background message listener
            self._receive_task = asyncio.create_task(self._listen_loop())
        except Exception as e:
            logger.error(f"Failed to connect to Sarvam STT: {e}")
            raise

    async def send_audio(self, audio_bytes: bytes):
        """
        Pushes inbound Mu-law/PCM binary streams directly into Sarvam's streaming lane.
        """
        if not self._is_connected or not self.ws_connection:
            return
        try:
            # Sarvam expects payload to be base64 string formatted inside RealtimeAudioInput
            b64_audio = base64.b64encode(audio_bytes).decode("utf-8")
            await self.ws_connection.send_realtime_audio_input(
                RealtimeAudioInput(audio=b64_audio)
            )
        except Exception as e:
            logger.debug(f"Error streaming audio to Sarvam: {e}")

    async def _listen_loop(self):
        """
        Processes incoming transcript updates and structural stream signals.
        """
        try:
            async for message in self.ws_connection:
                if message.event == "transcript.partial":
                    # Fire hook immediately if user triggers a voice interrupt (Barge-In)
                    await self.on_speech_started()
                    
                elif message.event == "transcript.final":
                    text = message.text
                    if text and text.strip():
                        logger.info(f"[Sarvam STT] Final Transcript: {text}")
                        await self.on_transcript(text)
                        
                elif message.event == "error":
                    logger.error(f"Sarvam STT streaming exception ({message.code}): {message.message}")
                    if message.is_fatal:
                        break
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Error inside Sarvam event processing lane: {e}")
        finally:
            self._is_connected = False

    async def disconnect(self):
        """
        Closes out connections cleanly.
        """
        self._is_connected = False
        if self._receive_task:
            self._receive_task.cancel()
        if self.ws_connection:
            try:
                await self.ws_connection.send_realtime_end(RealtimeEnd())
                # Safely exit context manager loop
                await self.ws_connection.__aexit__(None, None, None)
            except Exception:
                pass
            self.ws_connection = None
        logger.info("Sarvam STT connection cleaned up completely.")
