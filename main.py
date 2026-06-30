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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="VoiceHere", version="0.1.0")


@app.on_event("startup")
async def startup_event():
    try:
        config_keys = get_config_keys()
        logger.info("✓ Configuration loaded successfully")
    except ValueError as e:
        logger.error(f"✗ Configuration error: {e}")
        raise


@app.api_route("/health", methods=["GET", "POST"])
async def health_check():
    return {"status": "ok", "service": "voice-agent"}


def generate_plivo_xml(server_url: str) -> str:
    websocket_url = f"wss://{server_url.replace('https://', '').replace('http://', '')}/media-stream"
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Stream bidirectional="true" keepCallAlive="true" contentType="audio/x-mulaw;rate=8000">
        {websocket_url}
    </Stream>
</Response>
""".strip()


@app.post("/incoming-call")
async def incoming_call():
    xml_response = generate_plivo_xml(SERVER_URL)
    return PlainTextResponse(xml_response, media_type="application/xml")


# ============================================================================
# FIXED HELPER FUNCTION: Send Audio to Caller (Plivo Object Structure Match)
# ============================================================================

async def send_audio_to_caller(websocket: WebSocket, audio_bytes: bytes):
    """
    Send audio back to the caller over the WebSocket.
    
    Args:
        websocket: The WebSocket connection to Plivo
        audio_bytes: Raw audio bytes (mulaw format, 8000 Hz, headerless)
    """
    if not audio_bytes:
        return
        
    # Convert clean raw binary audio frames to base64 ASCII text string
    audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")
    
    # CRITICAL FIX: Plivo requires 'media' to be a structured dictionary with parameters, 
    # instead of just a raw base64 string payload value.
    message = {
        "event": "playAudio",
        "media": {
            "contentType": "audio/x-mulaw",
            "sampleRate": 8000,
            "payload": audio_base64
        }
    }
    
    await websocket.send_json(message)


# ============================================================================
# WEBSOCKET: Media Stream (Audio Bidirectional)
# ============================================================================

@app.websocket("/media-stream")
async def media_stream(websocket: WebSocket):
    await websocket.accept()

    call_id = None
    conversation_history = []
    handshake_ready = asyncio.Event()
    processing_lock = asyncio.Lock()  # ← ADD THIS

    async def on_transcript(transcript: str):
        if not transcript or not transcript.strip():
            return

        await handshake_ready.wait()

        # If already processing a response, skip this transcript
        if processing_lock.locked():
            logger.info(f"[SKIP] Agent busy, dropping transcript: {transcript[:40]}")
            return

        async with processing_lock:  # ← WRAP EVERYTHING IN LOCK
            if is_escalation_request(transcript):
                logger.info(f"[ESCALATE] Caller requested human: {transcript}")
                escalation_text = "Let me connect you to our support team, please hold for a moment."
                audio = await text_to_speech(escalation_text)
                await send_audio_to_caller(websocket, audio)
                await websocket.close()
                return

            response_text = await get_llm_response(transcript, conversation_history)
            logger.info(f"[LLM] Agent responded: {response_text[:80]}...")

            audio = await text_to_speech(response_text)
            await send_audio_to_caller(websocket, audio)

    stt = DeepgramSTT(on_transcript=on_transcript)

    try:
        await stt.connect()

        async def receive_from_plivo():
            nonlocal call_id
            while True:
                data = await websocket.receive_text()
                message = json.loads(data)
                event = message.get("event")

                if event == "start":
                    call_id = message.get("callId")
                    logger.info(f"✓ Call started - Call ID: {call_id}")
                    
                    # Fire greeting audio directly after confirmation handshake
                    greeting_audio = await text_to_speech(GREETING)
                    await send_audio_to_caller(websocket, greeting_audio)
                    logger.info(f"[TTS] Greeting sent to caller")
                    
                    handshake_ready.set()

                elif event == "media":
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