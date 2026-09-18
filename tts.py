import os
import base64
import logging
from sarvamai import SarvamAI

logger = logging.getLogger(__name__)

# Initialize Sarvam REST Client using your environment key
api_key = os.environ.get("SARVAM_API_KEY")
if not api_key:
    logger.warning("SARVAM_API_KEY is missing from environment variables!")

client = SarvamAI(api_subscription_key=api_key)

async def text_to_speech(text: str) -> bytes:
    """
    Converts incoming agent responses to raw Mu-law 8kHz audio streams via Sarvam Bulbul.
    """
    if not text or not text.strip():
        return b""

    try:
        # Request Mu-law 8000 Hz structure directly from Sarvam Bulbul v3
        response = client.text_to_speech.convert(
            text=text,
            model="bulbul:v3",
            language_code="en-IN",       # Set to "hi-IN" if your agent speaks Hindi
            speaker="shubh",             # Choose from: shubh, aditya, ritu, priya, neha, etc.
            speech_sample_rate=8000,     # Matches Plivo telephony stream constraints
            output_audio_codec="mulaw"   # Direct telephony-native output 
        )
        
        # Sarvam packages generated turns into an array of base64 strings
        if hasattr(response, "audios") and response.audios:
            combined_audio = "".join(response.audios)
            return base64.b64decode(combined_audio)
        
        logger.error("[Sarvam TTS] No audio payloads returned in response object.")
        return b""

    except Exception as e:
        logger.error(f"[Sarvam TTS] Failed to synthesize speech text: {e}")
        return b""