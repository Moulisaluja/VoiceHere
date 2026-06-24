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
    
    Plivo sends JSON messages with event types:
    - "start": Call connected, contains callId and metadata
    - "media": Audio chunk from caller (base64-encoded mulaw)
    - "stop": Call ended
    
    We echo the audio back to the caller for testing.
    Next phase will add STT/LLM/TTS here.
    """
    await websocket.accept()
    call_id = None
    
    try:
        while True:
            # Receive JSON message from Plivo
            data = await websocket.receive_text()
            message = json.loads(data)
            event = message.get("event")
            
            # ===== START EVENT =====
            if event == "start":
                call_id = message.get("callId")
                stream_id = message.get("streamId")
                logger.info(f"✓ Call started - Call ID: {call_id}, Stream ID: {stream_id}")
            
            # ===== MEDIA EVENT (Audio from caller) =====
            elif event == "media":
                # Decode base64 audio from Plivo
                audio_base64 = message.get("media")
                audio_bytes = base64.b64decode(audio_base64)
                
                logger.info(f"Received audio chunk: {len(audio_bytes)} bytes")
                
                # PHASE 2 (THIS PHASE): Echo the audio back for testing
                # PHASE 3: Replace with STT → LLM → TTS
                await send_audio_to_caller(websocket, audio_bytes)
            
            # ===== STOP EVENT =====
            elif event == "stop":
                logger.info(f"✓ Call ended - Call ID: {call_id}")
                break
    
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse JSON: {e}")
    except Exception as e:
        logger.error(f"Error in media stream: {e}")
    finally:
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
