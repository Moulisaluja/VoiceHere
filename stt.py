import os
import asyncio
import base64
import logging
import audioop
from typing import Callable, Awaitable
from dotenv import load_dotenv
from sarvamai import AsyncSarvamAI, RealtimeAudioInput, RealtimeEnd

logger = logging.getLogger(__name__)

load_dotenv()

class SarvamSTT:
    def __init__(self, on_transcript: Callable[[str], Awaitable[None]], on_speech_started: Callable[[], Awaitable[None]]):
        self.on_transcript = on_transcript
        self.on_speech_started = on_speech_started
        
        self.api_key = os.environ.get("SARVAM_API_KEY")
        if not self.api_key:
            raise ValueError("SARVAM_API_KEY is missing from environment/config")
            
        self.client = AsyncSarvamAI(api_subscription_key=self.api_key)
        self.ws_connection = None
        self._session_task = None
        self._is_connected = False
        self._connected_event = asyncio.Event()
        self.audio_state = None 

    async def connect(self):
        """
        Spins up the structural async runtime task for Sarvam streaming.
        """
        self._connected_event.clear()
        # Fire a fully self-sustained async context manager task
        self._session_task = asyncio.create_task(self._run_session())
        
        # Wait for the task to confirm connection established
        try:
            await asyncio.wait_for(self._connected_event.wait(), timeout=10.0)
        except asyncio.TimeoutException:
            logger.error("Timed out waiting to establish connection with Sarvam STT.")
            raise RuntimeError("Sarvam STT failed to initialize.")

    async def _run_session(self):
        """
        Keeps the connection active using standard async with layout structures.
        """
        try:
            # Native context manager instantiation pattern
            async with self.client.speech_to_text_realtime_streaming.connect(
                language_code="hi-IN",  # Set to "hi-IN" if your agent talks in Hindi
                stream_type="fast"
            ) as ws:
                self.ws_connection = ws
                self._is_connected = True
                self._connected_event.set()
                logger.info("✓ Connected to Sarvam STT Realtime Streaming Channel")
                
                # Standby message listening iteration loop
                async for message in ws:
                    event_type = getattr(message, "event", None)
                    
                    if event_type == "transcript.partial":
                        await self.on_speech_started()
                        
                    elif event_type == "transcript.final":
                        text = getattr(message, "text", "")
                        if text and text.strip():
                            logger.info(
                                "[TIMING] STT final transcript received: %s",
                                text,
                            )
                            await self.on_transcript(text)
                            
                    elif event_type == "error":
                        msg = getattr(message, 'message', 'Unknown Error')
                        code = getattr(message, 'code', 'No Code')
                        logger.error(f"Sarvam STT exception ({code}): {msg}")
                        break
        except Exception as e:
            logger.error(f"Error inside persistent Sarvam stream session: {e}")
        finally:
            self._is_connected = False
            self._connected_event.set()

    async def send_audio(self, audio_bytes: bytes):
        """
        Converts 8kHz Mu-law to 16kHz PCM and sends it directly to Sarvam.
        """
        if not self._is_connected or not self.ws_connection:
            return
        try:
            pcm_8k = audioop.ulaw2lin(audio_bytes, 2)
            pcm_16k, self.audio_state = audioop.ratecv(
                pcm_8k, 2, 1, 8000, 16000, self.audio_state
            )
            b64_audio = base64.b64encode(pcm_16k).decode("utf-8")
            
            await self.ws_connection.send_realtime_audio_input(
                RealtimeAudioInput(audio=b64_audio)
            )
        except Exception as e:
            logger.debug(f"Streaming write failure: {e}")

    async def disconnect(self):
        """
        Closes connection tasks and flushes memory slots cleanly.
        """
        self._is_connected = False
        if self.ws_connection:
            try:
                await self.ws_connection.send_realtime_end(RealtimeEnd())
            except Exception:
                pass
        if self._session_task:
            self._session_task.cancel()
            self._session_task = None
        self.ws_connection = None
        logger.info("Sarvam STT connection cleaned up completely.")
