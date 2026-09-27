"""
VoiceHere - AI-Powered Voice Agent for E-commerce
FastAPI server with Plivo telephony integration.
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse

import asyncio
import base64
import importlib
import json
import logging
import time

from config import get_config_keys, SERVER_URL
from stt import SarvamSTT
from tts import text_to_speech
from llm import get_llm_response_dynamic, GREETING


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="VoiceHere", version="0.1.0")


def cancel_task(task: asyncio.Task | None):
    """Cancel a task if it is still running."""
    if task and not task.done():
        task.cancel()


@app.on_event("startup")
async def startup_event():
    try:
        get_config_keys()

        llm_mod = importlib.import_module("llm")

        logger.info(
            "LLM_MODEL_NAME=%r, GROQ_key_present=%s",
            getattr(llm_mod, "LLM_MODEL_NAME", None),
            bool(getattr(llm_mod, "GROQ_API_KEY", None)),
        )

    except ValueError as exc:
        logger.error("Configuration error: %s", exc)
        raise


@app.api_route("/health", methods=["GET", "POST"])
async def health_check():
    return {
        "status": "ok",
        "service": "voice-agent",
    }


@app.get("/", include_in_schema=False)
async def root():
    return PlainTextResponse(
        "VoiceHere running — use /health for full status",
        status_code=200,
    )


@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return PlainTextResponse(
        content="",
        status_code=204,
    )


def generate_plivo_xml(server_url: str) -> str:
    websocket_url = (
        server_url
        .replace("https://", "")
        .replace("http://", "")
    )

    websocket_url = f"wss://{websocket_url}/media-stream"

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Stream
        bidirectional="true"
        keepCallAlive="true"
        contentType="audio/x-mulaw;rate=8000">
        {websocket_url}
    </Stream>
</Response>
""".strip()


@app.post("/incoming-call")
async def incoming_call():
    xml_response = generate_plivo_xml(SERVER_URL)

    return PlainTextResponse(
        xml_response,
        media_type="application/xml",
    )


async def send_audio_to_caller(
    websocket: WebSocket,
    audio_bytes: bytes,
):
    """Send mulaw audio to the caller through Plivo."""
    if not audio_bytes:
        return

    audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")

    message = {
        "event": "playAudio",
        "media": {
            "contentType": "audio/x-mulaw",
            "sampleRate": 8000,
            "payload": audio_base64,
        },
    }

    await websocket.send_json(message)


async def play_response_audio_if_active(
    websocket: WebSocket,
    response_text: str,
    state: dict,
) -> bool:
    """
    Generate and send TTS only if the response is still active.
    """

    if (
        not state.get("call_active")
        or not state.get("assistant_active")
    ):
        logger.info("[TTS] Response is no longer active")
        return False

    audio = await text_to_speech(response_text)

    # Caller may have interrupted while TTS was generating.
    if (
        not state.get("call_active")
        or not state.get("assistant_active")
    ):
        logger.info("[BARGE-IN] Dropping stale TTS audio")
        return False

    duration = len(audio) / 8000

    state["is_speaking"] = True

    await send_audio_to_caller(
        websocket,
        audio,
    )

    async def clear_speaking_after_playback():
        try:
            await asyncio.sleep(duration)
        except asyncio.CancelledError:
            pass
        finally:
            state["is_speaking"] = False

    old_timer = state.get("speaking_timer")

    if old_timer and not old_timer.done():
        old_timer.cancel()

    state["speaking_timer"] = asyncio.create_task(
        clear_speaking_after_playback()
    )

    return True


@app.websocket("/media-stream")
async def media_stream(websocket: WebSocket):
    await websocket.accept()

    call_id = None
    stream_id = None

    conversation_history = []
    handshake_ready = asyncio.Event()

    state = {
        "is_speaking": False,
        "assistant_active": False,
        "caller_speaking": False,
        "response_id": 0,
        "response_task": None,
        "speaking_timer": None,
        "call_active": True,
        "last_transcript": None,
        "last_transcript_time": None,
    }

    async def clear_plivo_audio():
        """
        Ask Plivo to immediately clear queued assistant audio.
        """
        if not stream_id:
            return

        try:
            await websocket.send_json(
                {
                    "event": "clearAudio",
                    "streamId": stream_id,
                }
            )

            logger.info("[BARGE-IN] Plivo audio clear sent")

        except Exception:
            logger.exception(
                "[BARGE-IN] Failed to clear Plivo audio"
            )

    def interrupt_assistant():
        """
        Cancel the current assistant response immediately.

        This function deliberately does not await the old response task.
        Waiting here adds latency before the caller's next response starts.
        """

        state["assistant_active"] = False
        state["is_speaking"] = False

        # Invalidate the previous response.
        state["response_id"] += 1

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
            logger.info("[BARGE-IN] Cancelling active response")
            response_task.cancel()

        # Clear the reference immediately so the next response
        # can be scheduled without waiting for the old task.
        state["response_task"] = None

        # Do not block the STT callback while sending clearAudio.
        if stream_id:
            asyncio.create_task(clear_plivo_audio())

    async def on_speech_started():
        """
        Sarvam can emit many partial events for one caller utterance.

        Only the first partial event should trigger interruption.
        """

        if state.get("caller_speaking"):
            return

        state["caller_speaking"] = True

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
        """
        Generate and play one assistant response.
        """

        current_task = asyncio.current_task()

        # Each response gets a unique ID.
        response_id = state["response_id"]

        state["assistant_active"] = True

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
                round(
                    (time.perf_counter() - llm_start) * 1000
                ),
            )

            # Do not play an LLM response created before interruption.
            if (
                response_id != state["response_id"]
                or not state.get("call_active")
                or not state.get("assistant_active")
            ):
                logger.info(
                    "[BARGE-IN] Ignoring stale LLM response"
                )
                return

            logger.info(
                "[LLM] Agent responded: %s...",
                response_text[:80],
            )

            tts_start = time.perf_counter()

            played = await play_response_audio_if_active(
                websocket,
                response_text,
                state,
            )

            logger.info(
                "[TIMING] TTS and audio send took: %sms",
                round(
                    (time.perf_counter() - tts_start) * 1000
                ),
            )

            # Check again because interruption can occur during TTS.
            if (
                not played
                or response_id != state["response_id"]
                or not state.get("assistant_active")
            ):
                logger.info(
                    "[BARGE-IN] Ignoring stale TTS response"
                )
                return

            if should_escalate:
                logger.info(
                    "[ESCALATE] Human assistance requested, "
                    "but transfer is not configured."
                )

            if should_end_call:
                logger.info(
                    "[CALL_END] Caller wants to end the call."
                )

                await asyncio.sleep(2.5)

                # Do not close the call if the caller interrupted.
                if response_id == state["response_id"]:
                    state["call_active"] = False
                    await websocket.close()

        except asyncio.CancelledError:
            logger.info("[BARGE-IN] Response cancelled")
            raise

        except Exception:
            logger.exception(
                "[RESPONSE] Unexpected response error"
            )

        finally:
            state["assistant_active"] = False
            state["is_speaking"] = False

            # Do not clear a newer response task.
            if state.get("response_task") is current_task:
                state["response_task"] = None

    async def on_transcript(transcript: str):
        """
        Process the final caller transcript.
        """

        if not transcript or not transcript.strip():
            return

        transcript = transcript.strip()

        # The final transcript completes the current caller utterance.
        state["caller_speaking"] = False

        now = time.monotonic()

        last_transcript = state.get("last_transcript")
        last_transcript_time = state.get("last_transcript_time")

        if (
            last_transcript == transcript
            and last_transcript_time is not None
            and now - last_transcript_time < 2.0
        ):
            logger.info(
                "[SKIP] Duplicate transcript: %s",
                transcript,
            )
            return

        state["last_transcript"] = transcript
        state["last_transcript_time"] = now

        await handshake_ready.wait()

        # Backup interruption in case the STT provider did not send
        # a partial event before the final transcript.
        response_task = state.get("response_task")

        if (
            state.get("is_speaking")
            or (
                response_task
                and not response_task.done()
            )
        ):
            logger.info(
                "[BARGE-IN] Final transcript interrupted assistant"
            )
            interrupt_assistant()

        # Do not use processing_lock here.
        # It adds latency and can drop the caller's transcript.
        state["response_task"] = asyncio.create_task(
            run_response(transcript)
        )

    stt = SarvamSTT(
        on_transcript=on_transcript,
        on_speech_started=on_speech_started,
    )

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
                        logger.info(
                            "[DEBUG] Raw start payload: %s",
                            message,
                        )

                        start_data = message.get(
                            "start",
                            message,
                        )

                        call_id = start_data.get("callId")
                        stream_id = start_data.get("streamId")

                        logger.info(
                            "Call started - Call ID: %s, Stream ID: %s",
                            call_id,
                            stream_id,
                        )

                        # Greeting is sent directly.
                        # It is not treated as an LLM response.
                        greeting_audio = await text_to_speech(
                            GREETING
                        )

                        await send_audio_to_caller(
                            websocket,
                            greeting_audio,
                        )

                        logger.info("[TTS] Greeting sent")

                        handshake_ready.set()

                    elif event == "media":
                        media_data = message.get("media")

                        if isinstance(media_data, dict):
                            audio_base64 = media_data.get(
                                "payload"
                            )
                        else:
                            audio_base64 = media_data

                        if audio_base64:
                            audio_bytes = base64.b64decode(
                                audio_base64
                            )

                            await stt.send_audio(audio_bytes)

                    elif event == "stop":
                        logger.info(
                            "Call ended - Call ID: %s",
                            call_id,
                        )
                        break

            except WebSocketDisconnect:
                logger.info(
                    "WebSocket disconnected for Call ID: %s",
                    call_id,
                )

            finally:
                state["call_active"] = False
                state["assistant_active"] = False

                cancel_task(
                    state.get("response_task")
                )

                cancel_task(
                    state.get("speaking_timer")
                )

        await receive_from_plivo()

    except Exception:
        logger.exception("[MEDIA] Error in media stream")

    finally:
        state["call_active"] = False
        state["assistant_active"] = False

        cancel_task(state.get("response_task"))
        cancel_task(state.get("speaking_timer"))

        await stt.disconnect()
