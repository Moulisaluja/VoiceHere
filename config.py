"""
Configuration loader for voice-agent.
Loads all environment variables via python-dotenv and exposes them as typed constants.
Raises ValueError at startup if any required variable is missing.
"""

import os
from dotenv import load_dotenv

# Load .env file from the current directory
load_dotenv()

# Define all required environment variables
REQUIRED_VARS = [
    "PLIVO_AUTH_ID",
    "PLIVO_AUTH_TOKEN",
    "DEEPGRAM_API_KEY",
    "GROQ_API_KEY",
    "SHOPIFY_STORE",
    "SHOPIFY_CLIENT_ID",
    "SHOPIFY_CLIENT_SECRET",
    "SERVER_URL",
    "ESCALATION_PHONE",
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

    return config


# Load and validate config at import time
_CONFIG = _load_config()

# Expose as typed constants
PLIVO_AUTH_ID: str = _CONFIG["PLIVO_AUTH_ID"]
PLIVO_AUTH_TOKEN: str = _CONFIG["PLIVO_AUTH_TOKEN"]
DEEPGRAM_API_KEY: str = _CONFIG["DEEPGRAM_API_KEY"]
GROQ_API_KEY: str = _CONFIG["GROQ_API_KEY"]
SHOPIFY_STORE: str = _CONFIG["SHOPIFY_STORE"]
SHOPIFY_CLIENT_ID: str = _CONFIG["SHOPIFY_CLIENT_ID"]
SHOPIFY_CLIENT_SECRET: str = _CONFIG["SHOPIFY_CLIENT_SECRET"]
SERVER_URL: str = _CONFIG["SERVER_URL"]
ESCALATION_PHONE: str = _CONFIG["ESCALATION_PHONE"]


def get_config_keys() -> list:
    """Return list of all config keys (not values) for startup verification."""
    return list(_CONFIG.keys())