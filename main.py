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
import time
import os
from config import get_config_keys, SERVER_URL
from stt import SarvamSTT
from tts import text_to_speech
from llm import get_llm_response_dynamic, GREETING  # ← Imported our new dynamic function
import importlib
from fastapi import Request

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
app = FastAPI(title="VoiceHere", version="0.1.0")

from plivo import RestClient
PLIVO_AUTH_ID = os.getenv("PLIVO_AUTH_ID")
PLIVO_AUTH_TOKEN = os.getenv("PLIVO_AUTH_TOKEN")
PLIVO_TRANSFER_ENDPOINT = (os.getenv("PUBLIC_URL") or SERVER_URL).rstrip("/") + "/plivo/transfer_xml"
plivo_client = RestClient(PLIVO_AUTH_ID, PLIVO_AUTH_TOKEN)

# Transfer XML endpoint (Plivo will call this during REST transfer)
@app.post("/plivo/transfer_xml")
async def plivo_transfer_xml(request: Request):
    to = request.query_params.get("to", "")
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Speak>Please wait while we connect you with our support team.</Speak>
  <Dial>
    <Number>{to}</Number>
  </Dial>
</Response>"""
    return PlainTextResponse(xml, media_type="application/xml")


def cancel_task(task: asyncio.Task | None):
    if task and not task.done():
        task.cancel()

GREETING_AUDIO_CACHE: bytes | None = None
@app.on_event("startup")
async def startup_event():

    global GREETING_AUDIO_CACHE
    try:
        GREETING_AUDIO_CACHE = await text_to_speech(GREETING)
        logger.info("[STARTUP] Cached greeting audio (%d bytes)", len(GREETING_AUDIO_CACHE))
        config_keys = get_config_keys()
        llm_mod = importlib.import_module("llm")
        logger.info(
        "LLM_MODEL_NAME=%r, GROQ_key_present=%s",
        getattr(llm_mod, "LLM_MODEL_NAME", None),
        bool(getattr(llm_mod, "GROQ_API_KEY", None)),
    )
    except ValueError as e:
        logger.exception("[STARTUP] Failed to pre-generate greeting TTS")
        logger.error(f"✗ Configuration error: {e}")
        raise



@app.api_route("/health", methods=["GET", "POST"])
async def health_check():
    return {"status": "ok", "service": "voice-agent"}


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
def sanitize_phone_number(phone: str) -> str:
    """Normalize transfer numbers to +<country><digits> (remove spaces/hyphens)."""
    if not phone:
        return ""
    sanitized = "".join(ch for ch in phone if ch.isdigit() or ch == "+")
    if not sanitized:
        return ""
    if not sanitized.startswith("+"):
        sanitized = "+" + sanitized
    return sanitized
    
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
    if (
        not state.get("call_active")
        or not state.get("assistant_active", True)
    ):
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
    state = {
        "is_speaking": False,
        "assistant_active": False,
        "response_task": None,
        "speaking_timer": None,
        "call_active": True,
        "last_transcript": None,
        "last_transcript_time": None,
    }
    def interrupt_assistant():
        """
        Fast, non-blocking interruption.

        Do not await the old response task here. Cancelling and waiting
        increases latency before the caller's next response starts.
        """
        state["assistant_active"] = False
        state["is_speaking"] = False

        speaking_timer = state.get("speaking_timer")
        if speaking_timer and not speaking_timer.done():
            speaking_timer.cancel()

        state["speaking_timer"] = None

        response_task = state.get("response_task")

        if (
            response_task
            and not response_task.done()
            and response_task is not asyncio.current_task()
        ):
            logger.info("[BARGE-IN] Cancelling response immediately")
            response_task.cancel()

        # Clear the reference immediately so the next transcript
        # can start a new response without waiting.
        state["response_task"] = None

        # Do not wait for Plivo either.
        if stream_id:
            asyncio.create_task(
                clear_plivo_audio()
            )


    async def clear_plivo_audio():
        try:
            await websocket.send_json({
                "event": "clearAudio",
                "streamId": stream_id,
            })
            logger.info("[BARGE-IN] Plivo audio clear sent")
        except Exception:
            logger.exception("[BARGE-IN] Failed to clear Plivo audio")


    async def on_speech_started():
        """
        Called immediately when Sarvam detects caller speech.
        """
        logger.info("[VAD] Caller started speaking")

        response_task = state.get("response_task")

        if (
            state.get("is_speaking")
            or (
                response_task
                and not response_task.done()
            )
        ):
            interrupt_assistant()
    
    async def run_response(transcript: str):
        state["assistant_active"] = True
        async with processing_lock:
            try:
                llm_start = time.perf_counter()

                response_text, should_escalate, should_end_call = (
                    await get_llm_response_dynamic(
                        transcript,
                        conversation_history,
                    )
                )

                logger.info(
                    "[TIMING] LLM total time: %sms",
                    round((time.perf_counter() - llm_start) * 1000),
                )

                logger.info(
                    "[LLM] Agent responded: %s...",
                    response_text[:80],
                )

                # llm.py already updates conversation_history.
                # Do not append the same messages here.

                tts_start = time.perf_counter()
                state["assistant_active"] = True
                played = await play_response_audio_if_active(
                    websocket,
                    response_text,
                    state,
                )

                logger.info(
                    "[TIMING] TTS and audio send took: %sms",
                    round((time.perf_counter() - tts_start) * 1000),
                )

                if not played:
                    return

                if should_escalate:
                    logger.info("[ESCALATE] Human assistance requested")
                    state["assistant_active"] = False

                    transfer_number = os.getenv("ESCALATE_PHONE", "").strip()
                    transfer_number = sanitize_phone_number(transfer_number)

                    if not transfer_number:
                        logger.warning("[ESCALATE] ESCALATE_PHONE not configured or invalid")
                        await play_response_audio_if_active(
                            websocket,
                            "Sorry, transfer is not configured right now. Our support team will contact you.",
                            state,
                        )
                        return

                    logger.info("[ESCALATE] Initiating REST transfer to %s", transfer_number)

                    # Build the public transfer URL Plivo will call to get Dial XML
                    transfer_url = f"{PLIVO_TRANSFER_ENDPOINT}?to={transfer_number}"
                    logger.info("[PLIVO_TRANSFER_URL] %s", transfer_url)

                    try:
                        # Run sync SDK call in thread to avoid blocking
                        resp = await asyncio.to_thread( 
                            plivo_client.calls.transfer, 
                            call_id, 
                            aleg_url=transfer_url, 
                            aleg_method="POST", 
                            legs="aleg" )
                        logger.info("[PLIVO_TRANSFER] response=%s", resp)
                    except Exception as e:
                        logger.exception("[PLIVO_TRANSFER] Failed to request transfer: %s", e)
                        await play_response_audio_if_active(
                            websocket,
                            "Unable to connect you right now. Please try again later.",
                            state,
                        )
                        return

                    # Let Plivo take over; do not race by closing websocket.
                    # Mark call inactive locally and return.
                    state["call_active"] = False
                    return                
                    

                if should_end_call:
                    logger.info("[CALL_END] Caller wants to end the call.")

                    await asyncio.sleep(2.5)
                    state["call_active"] = False
                    await websocket.close()

            except asyncio.CancelledError:
                state["assistant_active"] = False
                state["is_speaking"] = False
    
                speaking_timer = state.get("speaking_timer")
                if speaking_timer and not speaking_timer.done():
                    speaking_timer.cancel()
    
                logger.info("[BARGE-IN] Response cancelled")
                raise

            except Exception:
                logger.exception("[RESPONSE] Unexpected response error")

            finally:
                state["assistant_active"] = False
    
                current_task = asyncio.current_task()
                if state.get("response_task") is current_task:
                    state["response_task"] = None
            
    async def on_transcript(transcript: str):
        if not transcript or not transcript.strip():
            return

        transcript = transcript.strip()
        now = time.monotonic()

        last_transcript = state.get("last_transcript")
        last_transcript_time = state.get("last_transcript_time")

        if (
            last_transcript == transcript
            and last_transcript_time is not None
            and now - last_transcript_time < 2.0
        ):
            logger.info("[SKIP] Duplicate transcript: %s", transcript)
            return

        state["last_transcript"] = transcript
        state["last_transcript_time"] = now

        await handshake_ready.wait()

        # The partial transcript normally already interrupts the assistant.
        # This is a backup in case only the final transcript is received.
        response_task = state.get("response_task")

        if (
            state.get("is_speaking")
            or (
                response_task
                and not response_task.done()
            )
        ):
            logger.info("[BARGE-IN] Final transcript interrupted assistant")
            interrupt_assistant()

        # Start the new response immediately.
        state["response_task"] = asyncio.create_task(
            run_response(transcript)
        )
        
    stt = SarvamSTT(on_transcript=on_transcript, on_speech_started=on_speech_started)

    try:
        await stt.connect()

        async def receive_from_plivo():
            nonlocal call_id, stream_id
            try:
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

                        if GREETING_AUDIO_CACHE:
                            await send_audio_to_caller(websocket, GREETING_AUDIO_CACHE)
                        else:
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
                            # FIX: Explicitly closed execution brackets passing the buffer downstream!
                            await stt.send_audio(audio_bytes)

                    elif event == "stop":
                        logger.info(f"✓ Call ended - Call ID: {call_id}")
                        break

            except WebSocketDisconnect:
                logger.info(f"WebSocket disconnected for Call ID: {call_id}")
            finally:
                state["call_active"] = False
                cancel_task(state.get("response_task"))
                cancel_task(state.get("speaking_timer"))

        await receive_from_plivo()

    except Exception as e:
        logger.error(f"Error in media stream loop: {e}")
    finally:
        state["call_active"] = False
        await stt.disconnect()
