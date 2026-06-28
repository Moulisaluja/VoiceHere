"""
VoiceHere - AI-Powered Voice Agent for E-commerce
FastAPI server with Plivo telephony integration.
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse
import json
import base64
import logging
import asyncio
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
# HEALTH CHECK ENDPOINT (Accepts both GET and POST to handle monitoring pings)
# ============================================================================

@app.api_route("/health", methods=["GET", "POST"])
async def health_check():
    """Health check endpoint for Railway/monitoring."""
    return {"status": "ok", "service": "voice-agent"}


# ============================================================================
# PLIVO TELEPHONY INTEGRATION
# ============================================================================

def generate_plivo_xml(server_url: str) -> str:
    """
    Generate Plivo XML that opens a bidirectional WebSocket stream.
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
    """
    audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")
    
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
    """
    await websocket.accept()

    call_id = None
    conversation_history = []

    async def on_transcript(transcript: str):
        """Called by Deepgram STT when caller finishes speaking."""
        if not transcript or not transcript.strip():
            return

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
        logger.info(f"[LLM] Agent responded: {response_text[:80]}...")

        # Convert to speech and send back to caller
        audio = await text_to_speech(response_text)
        if audio:
            await send_audio_to_caller(websocket, audio)

    stt = DeepgramSTT(on_transcript=on_transcript)

    try:
        await stt.connect()

        # Send greeting immediately when call starts
        greeting_audio = await text_to_speech(GREETING)
        if greeting_audio:
            await send_audio_to_caller(websocket, greeting_audio)
            logger.info(f"[TTS] Greeting sent to caller")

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
                    # Plivo sends media as an object block: {"event": "media", "media": {"payload": "..."}}
                    media_data = message.get("media")
                    if isinstance(media_data, dict):
                        audio_base64 = media_data.get("payload")
                    else:
                        audio_base64 = media_data

                    if audio_base64:
                        audio_bytes = base64.b64decode(audio_base64)
                        await stt.send_audio(audio_bytes)

                elif event == "stop":
                    logger.info(f"✓ Call ended - Call ID: {call_id}")
                    break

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


if __name__ == "__main__":
    import uvicorn
    from config import PORT
    uvicorn.run(app, host="0.0.0.0", port=PORT)