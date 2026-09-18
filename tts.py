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
        # Request native 8000Hz Mu-law chunks straight from the engine
        response = client.text_to_speech.convert(
            text=text,
            model="bulbul:v3",
            language_code="en-IN",       # Set to "hi-IN" if your agent speaks Hindi
            speaker="shubh",             # Choose from: shubh, aditya, ritu, priya, neha, etc.
            speech_sample_rate=8000,     # Force 8kHz to match telephony constraints
            output_audio_codec="mulaw"   # Returns raw headerless mu-law inside base64 string
        )
        
        # Sarvam packages generated chunks inside a list under the .audios attribute
        if hasattr(response, "audios") and response.audios:
            # Combine all string fragments into one cohesive sequence
            combined_base64 = "".join(response.audios)
            # Safely unpack the base64 string into raw binary bytes
            raw_mulaw_bytes = base64.b64decode(combined_base64)
            
            logger.info(f"[Sarvam TTS] Successfully decoded {len(raw_mulaw_bytes)} raw mulaw bytes.")
            return raw_mulaw_bytes
        
        logger.error("[Sarvam TTS] Empty payload returned from endpoint response.")
        return b""

    except Exception as e:
        logger.error(f"[Sarvam TTS] Failed to synthesize speech text: {e}")
        return b""