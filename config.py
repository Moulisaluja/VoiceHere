"""
Configuration loader for voice-agent.
Loads all environment variables via python-dotenv and exposes them as typed constants.
Raises ValueError at startup if any required variable is missing.
"""

import os
from dotenv import load_dotenv

# Load .env file from the current directory
load_dotenv()

# Required — app cannot function without these
REQUIRED_VARS = [
    "PLIVO_AUTH_ID",
    "PLIVO_AUTH_TOKEN",
    "DEEPGRAM_API_KEY",
    "GROQ_API_KEY",
    "SERVER_URL",
    "ESCALATION_PHONE",
]

# Optional — app starts without these but related features won't work
OPTIONAL_VARS = [
    "SHOPIFY_STORE",
    "SHOPIFY_CLIENT_ID",
    "SHOPIFY_CLIENT_SECRET",
]


def _load_config() -> dict:
    """Load and validate all required environment variables."""
    config = {}
    missing_vars = []

    for var in REQUIRED_VARS:
        value = os.getenv(var)
        if not value:
            missing_vars.append(var)
        config[var] = value

    if missing_vars:
        raise ValueError(
            f"Missing required environment variables: {', '.join(missing_vars)}. "
            f"Please populate your .env file with all required keys."
        )

    for var in OPTIONAL_VARS:
        value = os.getenv(var)
        if not value:
            print(f"⚠  {var} not set — related feature will be unavailable")
        config[var] = value  # None if missing, that's fine

    return config


# Load and validate config at import time
_CONFIG = _load_config()

# Required constants
PLIVO_AUTH_ID: str = _CONFIG["PLIVO_AUTH_ID"]
PLIVO_AUTH_TOKEN: str = _CONFIG["PLIVO_AUTH_TOKEN"]
DEEPGRAM_API_KEY: str = _CONFIG["DEEPGRAM_API_KEY"]
GROQ_API_KEY: str = _CONFIG["GROQ_API_KEY"]
SERVER_URL: str = _CONFIG["SERVER_URL"].rstrip("/")  # strip trailing slash
ESCALATION_PHONE: str = _CONFIG["ESCALATION_PHONE"]

# Optional constants (may be None)
SHOPIFY_STORE: str | None = _CONFIG["SHOPIFY_STORE"]
SHOPIFY_CLIENT_ID: str | None = _CONFIG["SHOPIFY_CLIENT_ID"]
SHOPIFY_CLIENT_SECRET: str | None = _CONFIG["SHOPIFY_CLIENT_SECRET"]

# PORT — Railway sets this automatically, default 8000 for local dev
PORT: int = int(os.getenv("PORT", "8000"))


def get_config_keys() -> list:
    """Return list of all config keys (not values) for startup verification."""
    return list(_CONFIG.keys())