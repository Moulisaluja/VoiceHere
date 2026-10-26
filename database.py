"""
Non-blocking persistence helpers for VoiceHere.

Supabase failures are logged but never raised into the live call flow.
The voice call must continue even if the database is temporarily unavailable.
"""

import logging
import os
from typing import Any

import httpx

logger = logging.getLogger(__name__)

SUPABASE_URL = os.getenv("SUPABASE_URL", "").rstrip("/")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")

_HTTP_TIMEOUT = httpx.Timeout(
    connect=2.0,
    read=5.0,
    write=5.0,
    pool=2.0,
)


def supabase_is_configured() -> bool:
    return bool(SUPABASE_URL and SUPABASE_SERVICE_KEY)


def _headers() -> dict[str, str]:
    return {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "return=minimal",
    }


async def _insert_row(table: str, row: dict[str, Any]) -> None:
    """
    Insert one row into Supabase.

    Errors are logged and swallowed intentionally so database problems
    cannot break the active Plivo call.
    """
    if not supabase_is_configured():
        logger.warning(
            "[DB] Supabase is not configured; skipped insert into %s",
            table,
        )
        return

    url = f"{SUPABASE_URL}/rest/v1/{table}"

    try:
        async with httpx.AsyncClient(
            timeout=_HTTP_TIMEOUT,
            headers=_headers(),
        ) as client:
            response = await client.post(url, json=row)

        if response.is_error:
            logger.error(
                "[DB] Supabase insert failed: table=%s status=%s response=%s",
                table,
                response.status_code,
                response.text[:500],
            )
            return

        logger.info(
            "[DB] Supabase insert succeeded: table=%s call_id=%s",
            table,
            row.get("call_id"),
        )

    except Exception:
        logger.exception(
            "[DB] Supabase request failed: table=%s call_id=%s",
            table,
            row.get("call_id"),
        )


async def save_plivo_log(
    call_id: str | None,
    event_type: str,
    payload: dict[str, Any] | None = None,
) -> None:
    if not call_id:
        logger.warning(
            "[DB] Cannot save Plivo log because call_id is missing: %s",
            event_type,
        )
        return

    await _insert_row(
        "plivo_logs",
        {
            "call_id": str(call_id),
            "event_type": event_type,
            "payload": payload or {},
        },
    )


async def save_transcript(
    call_id: str | None,
    speaker: str,
    message: str,
) -> None:
    if not call_id:
        logger.warning(
            "[DB] Cannot save transcript because call_id is missing",
        )
        return

    message = (message or "").strip()

    if not message:
        return

    if speaker not in {"caller", "assistant"}:
        logger.warning("[DB] Invalid transcript speaker: %s", speaker)
        return

    await _insert_row(
        "transcripts",
        {
            "call_id": str(call_id),
            "speaker": speaker,
            "message": message,
        },
    )

async def get_call_rows(
    table: str,
    call_id: str,
) -> list[dict[str, Any]]:
    """
    Read rows belonging to one call from Supabase.

    Returns an empty list on failure so the dashboard request
    does not crash the Railway service.
    """
    if not supabase_is_configured():
        logger.warning(
            "[DB] Supabase is not configured; skipped read from %s",
            table,
        )
        return []

    params = {
        "call_id": f"eq.{call_id}",
        "order": "created_at.asc",
    }

    url = f"{SUPABASE_URL}/rest/v1/{table}"

    try:
        async with httpx.AsyncClient(
            timeout=_HTTP_TIMEOUT,
            headers=_headers(),
        ) as client:
            response = await client.get(url, params=params)

        if response.is_error:
            logger.error(
                "[DB] Supabase read failed: table=%s status=%s response=%s",
                table,
                response.status_code,
                response.text[:500],
            )
            return []

        data = response.json()
        return data if isinstance(data, list) else []

    except Exception:
        logger.exception(
            "[DB] Supabase read request failed: table=%s call_id=%s",
            table,
            call_id,
        )
        return []
