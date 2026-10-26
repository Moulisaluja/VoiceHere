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
from database import (
    get_call_rows,
    save_plivo_log,
    save_transcript,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
app = FastAPI(title="VoiceHere", version="0.1.0")

from plivo import RestClient
from plivo.utils import validate_v3_signature
PLIVO_AUTH_ID = os.getenv("PLIVO_AUTH_ID")
PLIVO_AUTH_TOKEN = os.getenv("PLIVO_AUTH_TOKEN")
plivo_client = RestClient(PLIVO_AUTH_ID, PLIVO_AUTH_TOKEN)


def public_url(path: str) -> str:
    """Public https:// URL for a path. Railway's proxy may report http, so force https."""
    base = (os.getenv("PUBLIC_URL") or SERVER_URL).strip().rstrip("/")
    host = base.replace("https://", "").replace("http://", "")
    return f"https://{host}{path}"


PLIVO_TRANSFER_ENDPOINT = public_url("/plivo/transfer_xml")
PLIVO_DIAL_RESULT_ENDPOINT = public_url("/plivo/dial_result")
DIAL_TIMEOUT_SECONDS = 30
STREAM_TIMEOUT_SECONDS = 1800  # cap a single call's stream at 30 min (Plivo default is 86400)
DIAL_FAILED_STATUSES = {"no-answer", "busy", "failed", "timeout"}


async def verify_plivo_signature(request: Request) -> bool:
    """Validate X-Plivo-Signature-V3 against the public URL Plivo called."""
    signature = request.headers.get("X-Plivo-Signature-V3", "")
    nonce = request.headers.get("X-Plivo-Signature-V3-Nonce", "")
    if not signature or not nonce or not PLIVO_AUTH_TOKEN:
        logger.warning("[PLIVO_SIG] Missing signature headers on %s", request.url.path)
        return False

    url = public_url(request.url.path)
    if request.url.query:
        url += "?" + request.url.query

    params = {}
    if request.method == "POST":
        form = await request.form()
        params = {key: str(value) for key, value in form.items()}

    try:
        valid = validate_v3_signature(
            request.method.upper(), url, nonce, PLIVO_AUTH_TOKEN, signature, params
        )
    except Exception:
        logger.exception("[PLIVO_SIG] Signature validation error on %s", request.url.path)
        return False

    if not valid:
        logger.warning("[PLIVO_SIG] Invalid signature on %s (url=%s)", request.url.path, url)
    return valid


def plivo_xml_response(body: str, status_code: int = 200) -> PlainTextResponse:
    xml = f'<?xml version="1.0" encoding="UTF-8"?>\n<Response>\n{body}\n</Response>'
    return PlainTextResponse(xml, status_code=status_code, media_type="application/xml")


# Transfer XML endpoint (Plivo will call this during REST transfer)
@app.post("/plivo/transfer_xml")
async def plivo_transfer_xml(request: Request):
    if not await verify_plivo_signature(request):
        return PlainTextResponse("Forbidden", status_code=403)

    to = sanitize_phone_number(os.getenv("ESCALATE_PHONE", ""))
    if not to:
        logger.warning("[ESCALATE] ESCALATE_PHONE not configured or invalid")
        return plivo_xml_response(
            "  <Speak>Sorry, we could not connect you right now. Please try again later.</Speak>\n"
            "  <Hangup/>"
        )

    # Optional caller ID; which numbers Plivo accepts here is undocumented, so test it.
    caller_id = sanitize_phone_number(os.getenv("ESCALATE_CALLER_ID", ""))
    caller_id_attr = f' callerId="{caller_id}"' if caller_id else ""

    return plivo_xml_response(
        f'  <Dial timeout="{DIAL_TIMEOUT_SECONDS}" action="{PLIVO_DIAL_RESULT_ENDPOINT}"'
        f' method="POST" dialMusic="real"{caller_id_attr}>\n'
        f"    <Number>{to}</Number>\n"
        f"  </Dial>"
    )


# Dial action endpoint (Plivo calls this when the transferred <Dial> ends)
@app.post("/plivo/dial_result")
async def plivo_dial_result(request: Request):
    if not await verify_plivo_signature(request):
        return PlainTextResponse("Forbidden", status_code=403)

    form = await request.form()
    dial_status = str(form.get("DialStatus", "")).lower()
    logger.info("[DIAL_RESULT] DialStatus=%s", dial_status)

    if dial_status in DIAL_FAILED_STATUSES:
        return plivo_xml_response(
            "  <Speak>Sorry, our support team is not available right now. "
            "Please call back later.</Speak>\n"
            "  <Hangup/>"
        )
    return plivo_xml_response("  <Hangup/>")


def cancel_task(task: asyncio.Task | None):
    if task and not task.done():
        task.cancel()

#for supabase logs
def schedule_persistence(coroutine):
    """
    Run database persistence in the background.

    Database failures must never interrupt the active voice call.
    """
    task = asyncio.create_task(coroutine)

    def report_failure(completed_task: asyncio.Task):
        try:
            completed_task.result()
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("[DB] Background persistence task failed")

    task.add_done_callback(report_failure)
    return task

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

# for supabase logs 

@app.get("/calls/{requested_call_id}")
async def get_call_details(
    requested_call_id: str,
    request: Request,
):
    """
    Return transcript and Plivo log data for one call.

    This is consumed by the Vercel dashboard:
    GET /api/calls/:id -> Railway /calls/:id
    """

    expected_token = os.getenv("RAILWAY_API_TOKEN", "")
    supplied_token = request.headers.get("Authorization", "")

    if expected_token:
        expected_header = f"Bearer {expected_token}"

        if supplied_token != expected_header:
            return PlainTextResponse(
                "Unauthorized",
                status_code=401,
            )

    call_id = str(requested_call_id)

    logger.info(
        "[DASHBOARD] Loading persisted data for call_id=%s",
        call_id,
    )

    transcript_rows = await get_call_rows(
        table="transcripts",
        call_id=call_id,
    )

    plivo_rows = await get_call_rows(
        table="plivo_logs",
        call_id=call_id,
    )

    transcript = [
        {
            "role": (
                "agent"
                if row.get("speaker") == "assistant"
                else "caller"
            ),
            "text": row.get("message", ""),
            "ts": row.get("created_at"),
        }
        for row in transcript_rows
        if row.get("message")
    ]

    plivo_logs = [
        {
            "ts": row.get("created_at"),
            "level": "INFO",
            "msg": (
                f"{row.get('event_type', 'event')}: "
                f"{row.get('payload', {})}"
            ),
        }
        for row in plivo_rows
    ]

    events = [
        {
            "ts": row.get("created_at"),
            "name": row.get("event_type", "event"),
            "detail": str(row.get("payload", {})),
        }
        for row in plivo_rows
    ]

    return {
        "transcript": transcript,
        "events": events,
        "plivo_logs": plivo_logs,
        "railway_logs": [],
        "performance": [],
    }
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
    <Stream bidirectional="true" keepCallAlive="true" streamTimeout="{STREAM_TIMEOUT_SECONDS}" contentType="audio/x-mulaw;rate=8000">
        {websocket_url}
    </Stream>
    <Wait length="30"/>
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
async def incoming_call(request: Request):
    if not await verify_plivo_signature(request):
        return PlainTextResponse("Forbidden", status_code=403)
   
    # for supabase logs
    
    form = await request.form()
    payload = {
        str(key): str(value)
        for key, value in form.items()
    }

    call_id = (
        payload.get("CallUUID")
        or payload.get("CallUuid")
        or payload.get("call_uuid")
    )

    logger.info(
        "[PLIVO] Incoming call received: call_id=%s",
        call_id,
    )

    schedule_persistence(
        save_plivo_log(
            call_id=call_id,
            event_type="incoming_call",
            payload=payload,
        )
    )

    # till here (supabase)
    
    xml_response = generate_plivo_xml(SERVER_URL)
    return PlainTextResponse(
        xml_response,
        media_type="application/xml",
    )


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

# for supabase logs 

@app.post("/plivo/hangup")
async def plivo_hangup(request: Request):
    """
    Optional Plivo hangup callback.

    Configure this URL in the Plivo application after deploying:
    https://YOUR-RAILWAY-DOMAIN.up.railway.app/plivo/hangup
    """
    if not await verify_plivo_signature(request):
        return PlainTextResponse("Forbidden", status_code=403)

    form = await request.form()
    payload = {
        str(key): str(value)
        for key, value in form.items()
    }

    call_id = (
        payload.get("CallUUID")
        or payload.get("CallUuid")
        or payload.get("call_uuid")
    )

    logger.info(
        "[PLIVO] Hangup callback received: call_id=%s",
        call_id,
    )

    schedule_persistence(
        save_plivo_log(
            call_id=call_id,
            event_type="hangup",
            payload=payload,
        )
    )

    return PlainTextResponse("OK", status_code=200)
    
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
        "escalating": False,
    }
    def interrupt_assistant():
        """
        Fast, non-blocking interruption.

        Do not await the old response task here. Cancelling and waiting
        increases latency before the caller's next response starts.
        """
        if state.get("escalating"):
            return  # never cancel a pending transfer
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

        if state.get("escalating"):
            return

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

                # for supabase logs
                
                schedule_persistence(
                    save_transcript(
                        call_id=call_id,
                        speaker="assistant",
                        message=response_text,
                    )
                )
                
                schedule_persistence(
                    save_plivo_log(
                        call_id=call_id,
                        event_type="assistant_response",
                        payload={
                            "message": response_text,
                            "should_escalate": should_escalate,
                            "should_end_call": should_end_call,
                        },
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

                if should_escalate:
                    # Set before playback so barge-in/transcripts can't drop the transfer.
                    state["escalating"] = True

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

                if not played and not (should_escalate and state.get("call_active")):
                    return

                if should_escalate:
                    logger.info("[ESCALATE] Human assistance requested")

                    # Audio is only *sent* at this point; wait for it to finish
                    # playing so the transfer doesn't cut off the handoff line.
                    speaking_timer = state.get("speaking_timer")
                    if played and speaking_timer and not speaking_timer.done():
                        await speaking_timer
                    await asyncio.sleep(0.3)  # small buffer for network/playback jitter

                    transfer_number = sanitize_phone_number(os.getenv("ESCALATE_PHONE", ""))

                    if not transfer_number:
                        logger.warning("[ESCALATE] ESCALATE_PHONE not configured or invalid")
                        state["escalating"] = False
                        await play_response_audio_if_active(
                            websocket,
                            "Sorry, transfer is not configured right now. Our support team will contact you.",
                            state,
                        )
                        return

                    logger.info("[ESCALATE] Initiating REST transfer to %s", transfer_number)

                    # The number is read server-side by /plivo/transfer_xml, not passed in the URL.
                    transfer_url = PLIVO_TRANSFER_ENDPOINT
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
                        state["escalating"] = False
                        await play_response_audio_if_active(
                            websocket,
                            "Unable to connect you right now. Please try again later.",
                            state,
                        )
                        return

                    # Hand the call to Plivo: end our stream so the transfer XML runs.
                    # The "connecting you" audio already finished (waited above).
                    # This must be the last step: closing the socket makes the receive
                    # loop's finally cancel this task, so nothing is awaited after it.
                    state["assistant_active"] = False
                    state["call_active"] = False
                    try:
                        await websocket.close()
                    except Exception:
                        logger.exception("[ESCALATE] Failed to close media stream after transfer")
                    return


                if should_end_call:
                    logger.info("[CALL_END] Caller wants to end the call.")

                    # Let the goodbye line finish playing.
                    speaking_timer = state.get("speaking_timer")
                    if speaking_timer and not speaking_timer.done():
                        await speaking_timer
                    await asyncio.sleep(0.3)  # small buffer for network/playback jitter

                    state["call_active"] = False
                    # Hang up via the API: just closing the socket would make Plivo
                    # run the <Wait> after <Stream> and leave the caller in silence.
                    # This must be the last step: the hangup closes the socket, and the
                    # receive loop's finally then cancels this task.
                    try:
                        await asyncio.to_thread(plivo_client.calls.delete, call_id)
                        logger.info("[CALL_END] Hangup requested for %s", call_id)
                    except Exception:
                        logger.exception("[CALL_END] API hangup failed, closing stream instead")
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

        if state.get("escalating"):
            logger.info("[ESCALATE] Ignoring transcript during transfer: %s", transcript)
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

        # for supabase logs 
        schedule_persistence(
            save_transcript(
                call_id=call_id,
                speaker="caller",
                message=transcript,
            )
        )
        
        schedule_persistence(
            save_plivo_log(
                call_id=call_id,
                event_type="transcript_received",
                payload={
                    "speaker": "caller",
                    "message": transcript,
                },
            )
        )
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

                        # for supabase logs
                        logger.info(
                            "✓ Call started - Call ID: %s, Stream ID: %s",
                            call_id,
                            stream_id,
                        )
                    
                        schedule_persistence(
                            save_plivo_log(
                                call_id=call_id,
                                event_type="stream_started",
                                payload=message,
                            )
                        )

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

                        # for supabase logs 
                        
                        schedule_persistence(
                            save_plivo_log(
                                call_id=call_id,
                                event_type="stream_stopped",
                                payload=message,
                            )
                        )
                        break

            except WebSocketDisconnect:
                logger.info(f"WebSocket disconnected for Call ID: {call_id}")
            finally:
                state["call_active"] = False

                # for supabase logs 
                
                schedule_persistence(
                    save_plivo_log(
                        call_id=call_id,
                        event_type="stream_closed",
                        payload={
                            "stream_id": stream_id,
                        },
                    )
                )
                cancel_task(state.get("response_task"))
                cancel_task(state.get("speaking_timer"))

        await receive_from_plivo()

    except Exception as e:
        logger.error(f"Error in media stream loop: {e}")
    finally:
        state["call_active"] = False
        await stt.disconnect()
