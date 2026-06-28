"""
VoiceHere - AI-Powered Voice Agent for E-commerce
FastAPI server with Plivo telephony integration.

PHASE 2: Plivo Telephony Integration & Audio Echo Testing

HOW TO RUN:
-----------
1. Activate venv:
   source venv/bin/activate

2. Start the server:
   python main.py
   OR with auto-reload during development:
   uvicorn main:app --reload --port 8000

3. Test health endpoint in another terminal:
   curl http://localhost:8000/health
   Expected: {"status": "ok", "service": "voice-agent"}

4. Deploy to Railway to get a public URL for Plivo:
   - Push to GitHub
   - Railway auto-deploys
   - Copy the Railway URL (e.g., https://voicehere-production.up.railway.app)
   - Update Plivo console: Phone Numbers > Edit > Voice Callback URL:
     https://voicehere-production.up.railway.app/incoming-call

5. Test the audio echo:
   - Call your Plivo DID number
   - You should hear your own voice echoed back
   - Server logs show: "Received audio chunk: X bytes"
   - This confirms the WebSocket round-trip is working

WHAT THIS PHASE DOES:
---------------------
- /incoming-call (POST): Returns Plivo XML to open bidirectional WebSocket
- /media-stream (WebSocket): Receives audio from Plivo, echoes it back
- No STT/LLM yet - just audio echo for testing the plumbing
- Next phase: Add STT (speech-to-text), LLM (response generation), TTS (text-to-speech)
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse
import json
import base64
import logging
from config import get_config_keys, SERVER_URL
from stt import DeepgramSTT
from tts import text_to_speech
from llm import get_llm_response, is_escalation_request, GREETING

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="VoiceHere", version="0.1.0")


# ============================================================================
# STARTUP EVENT: Verify all config keys are loaded
# ============================================================================

@app.on_event("startup")
async def startup_event():
    """Load and verify all configuration on startup."""
    try:
        config_keys = get_config_keys()
        logger.info("✓ Configuration loaded successfully")
        logger.info(f"✓ Loaded config keys: {', '.join(sorted(config_keys))}")
    except ValueError as e:
        logger.error(f"✗ Configuration error: {e}")
        raise


# ============================================================================
# HEALTH CHECK ENDPOINT
# ============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint for Railway/monitoring."""
    return {"status": "ok", "service": "voice-agent"}


# ============================================================================
# PLIVO TELEPHONY INTEGRATION
# ============================================================================

def generate_plivo_xml(server_url: str) -> str:
    """
    Generate Plivo XML that opens a bidirectional WebSocket stream.
    
    Args:
        server_url: Your public URL (e.g., https://voicehere.up.railway.app)
    
    Returns:
        Plivo XML as string
    """
    websocket_url = f"wss://{server_url.replace('https://', '').replace('http://', '')}/media-stream"
    
    plivo_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Stream bidirectional="true" keepCallAlive="true" contentType="audio/x-mulaw;rate=8000">
        {websocket_url}
    </Stream>
</Response>
"""
    return plivo_xml.strip()


@app.post("/incoming-call")
async def incoming_call():
    """
    Plivo webhook for incoming calls.
    
    When a call comes in to your Plivo DID, Plivo POSTs to this endpoint.
    We respond with XML that opens a bidirectional WebSocket to /media-stream.
    """
    xml_response = generate_plivo_xml(SERVER_URL)
    logger.info("Incoming call received, opening WebSocket stream")
    return PlainTextResponse(xml_response, media_type="application/xml")


# ============================================================================
# HELPER FUNCTION: Send Audio to Caller
# ============================================================================

async def send_audio_to_caller(websocket: WebSocket, audio_bytes: bytes):
    """
    Send audio back to the caller over the WebSocket.
    
    Args:
        websocket: The WebSocket connection to Plivo
        audio_bytes: Raw audio bytes (mulaw format, 8000 Hz)
    """
    # Base64 encode the audio
    audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")
    
    # Send in Plivo JSON format
    message = {
        "event": "playAudio",
        "media": audio_base64
    }
    
    await websocket.send_json(message)


# ============================================================================
# WEBSOCKET: Media Stream (Audio Bidirectional)
# ============================================================================

@app.websocket("/media-stream")
async def media_stream(websocket: WebSocket):
    """
    WebSocket endpoint for bidirectional audio streaming with Plivo.
    Phase 3-5: STT → LLM → TTS pipeline.
    """
    await websocket.accept()

    # Per-call state — never shared between calls
    call_id = None
    conversation_history = []

    # Initialise STT with a callback that runs the full LLM → TTS pipeline
    async def on_transcript(transcript: str):
        """Called by Deepgram STT when caller finishes speaking."""

        # Check for escalation first
        if is_escalation_request(transcript):
            logger.info(f"[ESCALATE] Caller requested human: {transcript}")
            escalation_text = "Let me connect you to our support team, please hold for a moment."
            audio = await text_to_speech(escalation_text)
            if audio:
                await send_audio_to_caller(websocket, audio)
            await websocket.close()
            return

        # Get LLM response
        response_text = await get_llm_response(transcript, conversation_history)

        # Convert to speech and send back to caller
        audio = await text_to_speech(response_text)
        if audio:
            await send_audio_to_caller(websocket, audio)

    stt = DeepgramSTT(on_transcript=on_transcript)

    try:
        # Connect to Deepgram STT
        await stt.connect()

        # Send greeting immediately when call starts
        greeting_audio = await text_to_speech(GREETING)
        if greeting_audio:
            await send_audio_to_caller(websocket, greeting_audio)
            logger.info(f"[TTS] Greeting sent to caller")

        import asyncio

        async def receive_from_plivo():
            """Receive audio from Plivo and forward to Deepgram."""
            nonlocal call_id
            while True:
                data = await websocket.receive_text()
                message = json.loads(data)
                event = message.get("event")

                if event == "start":
                    call_id = message.get("callId")
                    logger.info(f"✓ Call started - Call ID: {call_id}")

                elif event == "media":
                    audio_base64 = message.get("media")
                    if audio_base64:
                        audio_bytes = base64.b64decode(audio_base64)
                        await stt.send_audio(audio_bytes)

                elif event == "stop":
                    logger.info(f"✓ Call ended - Call ID: {call_id}")
                    break

        # Run Plivo receiver and Deepgram transcript listener concurrently
        await asyncio.gather(
            receive_from_plivo(),
            stt.receive_transcripts()
        )

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"Error in media stream: {e}")
    finally:
        await stt.close()
        try:
            await websocket.close()
        except Exception:
            pass

# ============================================================================
# ROOT ROUTE (for reference)
# ============================================================================

@app.get("/")
async def root():
    """Root route - lists available endpoints."""
    return {
        "service": "VoiceHere - AI Voice Agent",
        "version": "0.1.0",
        "endpoints": {
            "GET /health": "Health check",
            "POST /incoming-call": "Plivo webhook (receives incoming calls)",
            "WebSocket /media-stream": "Bidirectional audio stream",
        },
        "docs": "/docs"
    }


if __name__ == "__main__":
    import uvicorn
    from config import PORT
    # In production, Railway starts the app via Procfile using $PORT env var.
    # This block only runs when you do `python main.py` locally.
    uvicorn.run(app, host="0.0.0.0", port=PORT)
