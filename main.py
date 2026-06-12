"""
FastAPI application for inbound voice agent.
Handles incoming phone calls, WebSocket audio streaming, STT, LLM, and TTS.
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
import uvicorn

from config import get_config_keys

# Initialize FastAPI app
app = FastAPI(
    title="VoiceHere - Inbound Voice Agent",
    description="An intelligent voice agent for Indian e-commerce",
    version="0.1.0"
)


@app.on_event("startup")
async def startup_event():
    """
    Print all loaded config keys (not values) to verify configuration at startup.
    """
    keys = get_config_keys()
    print("✓ Configuration loaded successfully")
    print(f"✓ Loaded config keys: {', '.join(sorted(keys))}")


@app.get("/health")
async def health_check():
    """
    Health check endpoint for monitoring and load balancers.
    Returns status of the voice agent service.
    """
    return {"status": "ok", "service": "voice-agent"}


if __name__ == "__main__":
    # Run the FastAPI app
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )