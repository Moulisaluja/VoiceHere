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
from llm import get_llm_response_dynamic, GREETING  # ← Imported our new dynamic function
import importlib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="VoiceHere", version="0.1.0")


def cancel_task(task: asyncio.Task | None):
    if task and not task.done():
        task.cancel()

@app.on_event("startup")
async def startup_event():
    try:
        config_keys = get_config_keys()
        llm_mod = importlib.import_module("llm")
        logger.info(
            f"LLM_MODEL_NAME={getattr(llm_mod, 'LLM_MODEL_NAME', None)!r}, "
            f"LLM_FALLBACK_MODEL={getattr(llm_mod, 'LLM_FALLBACK_MODEL', None)!r}, "
            f"GROQ_key_present={bool(getattr(llm_mod, 'GROQ_API_KEY', None))}"
        )
    except ValueError as e:
        logger.error(f"✗ Configuration error: {e}")
        raise



@app.api_route("/health", methods=["GET", "POST"])
async def health_check():
    return {"status": "ok", "service": "voice-agent"}


from fastapi.responses import PlainTextResponse

@app.get("/", include_in_schema=False)
async def root():
    return PlainTextResponse("VoiceHere running — use /health for full status", status_code=200)

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    # return No Content so browsers don't repeatedly request and log 404s
    return PlainTextResponse(status_code=204)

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
    """
    if not audio_bytes:
        return
        
    audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")
    
    message = {
        "event": "playAudio",
        "media": {
            "contentType": "audio/x-mulaw",
            "sampleRate": 8000,
            "payload": audio_base64
        }
    }
    
    await websocket.send_json(message)


async def play_response_audio_if_active(websocket: WebSocket, response_text: str, state: dict) -> bool:
    if not state.get("call_active"):
        logger.info("[LLM] Call inactive, skipping TTS playback")
        return False

    audio = await text_to_speech(response_text)
    if not state.get("call_active"):
        logger.info("[LLM] Call ended before playback, dropping generated audio")
        return False

    duration = len(audio) / 8000  # mulaw 8kHz mono = 1 byte/sample
    state["is_speaking"] = True
    await send_audio_to_caller(websocket, audio)

    async def _clear_speaking():
        await asyncio.sleep(duration)
        state["is_speaking"] = False

    state["speaking_timer"] = asyncio.create_task(_clear_speaking())
    return True


# ============================================================================
# WEBSOCKET: Media Stream (Audio Bidirectional)
# ============================================================================

@app.websocket("/media-stream")
async def media_stream(websocket: WebSocket):
    await websocket.accept()

    call_id = None
    stream_id = None
    conversation_history = []
    handshake_ready = asyncio.Event()
    processing_lock = asyncio.Lock()
    state = {"is_speaking": False, "response_task": None, "speaking_timer": None, "call_active": True}
    plivo_receive_task: asyncio.Task | None = None
    stt_receive_task: asyncio.Task | None = None

    async def run_response(transcript: str):
        async with processing_lock:
            try:
                response_text, should_escalate = await get_llm_response_dynamic(
                    transcript, conversation_history
                )
                logger.info(f"[LLM] Agent responded: {response_text[:80]}...")

                played = await play_response_audio_if_active(websocket, response_text, state)
                if not played:
                    return

                if should_escalate:
                    logger.info("[ESCALATE] Groq flagged escalation intent.")
                    await asyncio.sleep(2.5)
                    await websocket.close()

            except asyncio.CancelledError:
                cancel_task(state.get("speaking_timer"))
                state["is_speaking"] = False
                state["response_task"] = None
                logger.info("[BARGE-IN] Response cancelled mid-flight")
                raise
            finally:
                state["response_task"] = None

    async def on_transcript(transcript: str):
        if not transcript or not transcript.strip():
            return
        await handshake_ready.wait()

        if processing_lock.locked():
            logger.info(f"[SKIP] Agent busy, dropping transcript: {transcript[:40]}")
            return

        state["response_task"] = asyncio.create_task(run_response(transcript))

    async def on_speech_started():
        if state["is_speaking"] and stream_id:
            logger.info("[BARGE-IN] Caller speaking, clearing audio")
            await websocket.send_json({"event": "clearAudio", "streamId": stream_id})
        cancel_task(state.get("response_task"))
        state["is_speaking"] = False

    stt = DeepgramSTT(on_transcript=on_transcript, on_speech_started=on_speech_started)

    try:
        await stt.connect()

        async def receive_from_plivo():
            nonlocal call_id, stream_id
            while True:
                data = await websocket.receive_text()
                message = json.loads(data)
                event = message.get("event")

                if event == "start":
                    logger.info(f"[DEBUG] raw start payload: {message}")  # confirm shape once, then remove
                    start_data = message.get("start", message)
                    call_id = start_data.get("callId")
                    stream_id = start_data.get("streamId")
                    logger.info(f"✓ Call started - Call ID: {call_id}, Stream ID: {stream_id}")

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
                    state["call_active"] = False
                    cancel_task(state.get("response_task"))
                    cancel_task(state.get("speaking_timer"))
                    break

        plivo_receive_task = asyncio.create_task(receive_from_plivo())
        stt_receive_task = asyncio.create_task(stt.receive_transcripts())
        done, pending = await asyncio.wait(
            {plivo_receive_task, stt_receive_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for pending_task in pending:
            pending_task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for done_task in done:
            done_task.result()

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
    except Exception as e:
        logger.error(f"Error in media stream: {e}")
    finally:
        state["call_active"] = False
        cancel_task(state.get("response_task"))
        cancel_task(state.get("speaking_timer"))
        cancel_task(plivo_receive_task)
        cancel_task(stt_receive_task)
        await stt.close()
        try:
            await websocket.close()
        except Exception:
            pass

if __name__ == "__main__":
    import uvicorn
    from config import PORT
    uvicorn.run(app, host="0.0.0.0", port=PORT)
