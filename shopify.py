"""
Shopify Admin API client for VoiceHere voice agent.
Read-only access. Optimized for low-latency voice conversations.
"""

import re
import logging
import time
import httpx
from config import SHOPIFY_STORE, SHOPIFY_CLIENT_ID, SHOPIFY_CLIENT_SECRET

logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION
# ============================================================================

SHOPIFY_API_VERSION = "2024-01"
BASE_URL = f"https://{SHOPIFY_STORE}/admin/api/{SHOPIFY_API_VERSION}"
TIMEOUT = httpx.Timeout(10.0)

# ============================================================================
# TOKEN CACHE — one token reused until expiry, never fetched per-request
# ============================================================================

_token_cache = {
    "token": None,
    "expires_at": 0.0
}

# Shared HTTP client — one instance for app lifetime, keeps connections alive
_http_client: httpx.AsyncClient | None = None


def _get_http_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            timeout=TIMEOUT,
            headers={"Content-Type": "application/json"},
            http2=False
        )
    return _http_client


# ============================================================================
# AUTHENTICATION
# ============================================================================

async def _get_access_token() -> str:
    """
    Return a cached Shopify access token, refreshing only when expired.
    Token expiry buffer: 60 seconds before actual expiry.
    """
    now = time.time()
    if _token_cache["token"] and now < _token_cache["expires_at"] - 60:
        return _token_cache["token"]

    # Check credentials are available
    if not SHOPIFY_STORE or not SHOPIFY_CLIENT_ID or not SHOPIFY_CLIENT_SECRET:
        raise ShopifyUnavailableError(
            "Shopify credentials not configured. "
            "Set SHOPIFY_STORE, SHOPIFY_CLIENT_ID, SHOPIFY_CLIENT_SECRET in .env"
        )

    logger.info("[Shopify] Requesting new access token")
    client = _get_http_client()

    try:
        response = await client.post(
            f"https://{SHOPIFY_STORE}/admin/oauth/access_token",
            json={
                "client_id": SHOPIFY_CLIENT_ID,
                "client_secret": SHOPIFY_CLIENT_SECRET,
                "grant_type": "client_credentials"
            }
        )
        response.raise_for_status()
        data = response.json()

        token = data.get("access_token")
        if not token:
            raise ShopifyAuthError(
                f"No access token in Shopify response. Got keys: {list(data.keys())}"
            )

        # Shopify tokens typically last 24 hours — cache for 23 hours
        expires_in = data.get("expires_in", 82800)
        _token_cache["token"] = token
        _token_cache["expires_at"] = now + expires_in
        logger.info("[Shopify] Access token obtained and cached")
        return token

    except httpx.HTTPStatusError as e:
        status = e.response.status_code
        if status == 401:
            raise ShopifyAuthError("Invalid Shopify Client ID or Secret")
        if status == 403:
            raise ShopifyAuthError("Shopify access forbidden — check app permissions")
        raise ShopifyAPIError(f"Token request failed with status {status}")


# ============================================================================
# HTTP HELPERS
# ============================================================================

async def _get(endpoint: str, params: dict = None) -> dict:
    """
    Make an authenticated GET request to Shopify Admin API.
    Handles auth, errors, and JSON parsing in one place.
    """
    token = await _get_access_token()
    client = _get_http_client()

    url = f"{BASE_URL}{endpoint}"
    start = time.time()

    try:
        response = await client.get(
            url,
            headers={"X-Shopify-Access-Token": token},
            params=params or {}
        )
        elapsed = round((time.time() - start) * 1000)
        logger.info(f"[Shopify] GET {endpoint} → {response.status_code} ({elapsed}ms)")

        _handle_response_errors(response, endpoint)
        return response.json()

    except (ShopifyAPIError, ShopifyAuthError, ShopifyUnavailableError):
        raise
    except httpx.TimeoutException:
        raise ShopifyAPIError(f"Shopify request timed out: {endpoint}")
    except Exception as e:
        raise ShopifyAPIError(f"Unexpected error calling {endpoint}: {e}")


def _handle_response_errors(response: httpx.Response, endpoint: str):
    """Raise business-friendly errors for known HTTP status codes."""
    status = response.status_code
    if status == 200:
        return
    if status == 401:
        raise ShopifyAuthError("Shopify authentication failed — token may have expired")
    if status == 403:
        raise ShopifyAuthError("Shopify access forbidden — check app permissions")
    if status == 404:
        raise ShopifyNotFoundError(f"Resource not found: {endpoint}")
    if status == 422:
        raise ShopifyAPIError(f"Invalid request to Shopify: {response.text[:100]}")
    if status == 429:
        raise ShopifyAPIError("Shopify rate limit exceeded — please wait a moment")
    if status >= 500:
        raise ShopifyAPIError(f"Shopify server error ({status}) — try again shortly")
    raise ShopifyAPIError(f"Shopify returned unexpected status {status}")


# ============================================================================
# CUSTOM EXCEPTIONS
# ============================================================================

class ShopifyAPIError(Exception):
    """General Shopify API error."""

class ShopifyAuthError(ShopifyAPIError):
    """Authentication or permission failure."""

class ShopifyNotFoundError(ShopifyAPIError):
    """Resource not found on Shopify."""

class ShopifyUnavailableError(ShopifyAPIError):
    """Shopify credentials not configured."""


# ============================================================================
# ORDER NUMBER EXTRACTION — used by llm.py to detect order numbers in speech
# ============================================================================
def extract_order_number(text: str) -> str | None:
    """
    Extract alphanumeric order number from caller's speech.
    Requires minimum 8 characters to avoid partial matches.
    
    Handles:
    - Spoken letters + numbers: "p t s d three five six zero" → "PTSD3560"
    - Direct alphanumeric: "PTSD3560"
    - NATO alphabet: "papa tango sierra delta three five six zero"
    """
    if not text:
        return None

    # Word-to-digit mapping
    word_to_digit = {
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"
    }

    # NATO alphabet
    nato_to_letter = {
        "alpha": "A", "bravo": "B", "charlie": "C", "delta": "D",
        "echo": "E", "foxtrot": "F", "golf": "G", "hotel": "H",
        "india": "I", "juliet": "J", "kilo": "K", "lima": "L",
        "mike": "M", "november": "N", "oscar": "O", "papa": "P",
        "quebec": "Q", "romeo": "R", "sierra": "S", "tango": "T",
        "uniform": "U", "victor": "V", "whiskey": "W", "xray": "X",
        "yankee": "Y", "zulu": "Z"
    }

    # Filler words to skip
    filler = {
        "my", "order", "number", "is", "it", "the", "please", "sure",
        "okay", "yeah", "and", "with", "for", "a", "an", "no", "so",
        "i", "me", "to", "of", "hi", "hello", "its", "that"
    }

    text_lower = text.lower().strip()

    # First: direct alphanumeric already in text e.g. "PTSD3560"
    direct_match = re.search(r'\b([A-Za-z]{2,6}\d{3,7})\b', text)
    if direct_match:
        result = direct_match.group(1).upper()
        if len(result) >= 8:
            logger.info(f"[extract_order] Direct match: {result}")
            return result

    # Second: reconstruct from spoken tokens
    tokens = text_lower.split()
    reconstructed = []

    for token in tokens:
        token_clean = token.strip(".,!?")
        if token_clean in filler:
            continue
        if token_clean in word_to_digit:
            reconstructed.append(word_to_digit[token_clean])
        elif token_clean in nato_to_letter:
            reconstructed.append(nato_to_letter[token_clean])
        elif len(token_clean) == 1 and token_clean.isalpha():
            reconstructed.append(token_clean.upper())
        elif token_clean.isdigit():
            reconstructed.append(token_clean)

    if reconstructed:
        result = "".join(reconstructed)
        has_letter = any(c.isalpha() for c in result)
        has_digit = any(c.isdigit() for c in result)

        # CRITICAL: only return if complete order number length reached
        if has_letter and has_digit and len(result) >= 8:
            logger.info(f"[extract_order] Reconstructed: {result}")
            return result
        else:
            logger.info(f"[extract_order] Incomplete ({len(result)} chars), skipping: {result}")
            return None

    # Pure numeric fallback
    numeric_match = re.search(r'\b(\d{4,7})\b', text_lower)
    if numeric_match:
        return numeric_match.group(1)

    return None

# ============================================================================
# BUSINESS FUNCTIONS — what llm.py actually calls
# ============================================================================

async def get_order_by_name(order_number: str) -> str:
    """
    Look up an order by its order number (e.g. "1045" → searches for "#1045").
    Returns a natural language string suitable for the LLM to relay to the caller.

    Args:
        order_number: The numeric order number extracted from caller's speech

    Returns:
        Human-readable order status string
    """
    if not SHOPIFY_STORE or not SHOPIFY_CLIENT_ID or not SHOPIFY_CLIENT_SECRET:
        return "Order lookup is not available right now."

    try:
        data = await _get("/orders.json", params={
            "name": f"#{order_number}",
            "status": "any",
            "limit": 1
        })

        orders = data.get("orders", [])
        if not orders:
            return f"I could not find an order with number {order_number}. Could you double-check the number?"

        order = orders[0]
        order_name = order.get("name", f"#{order_number}")
        financial = order.get("financial_status", "unknown")
        fulfillment = order.get("fulfillment_status") or "being processed"
        created = order.get("created_at", "")[:10]  # just the date part

        # Build a natural sentence for the LLM to use
        status_text = (
            f"Order {order_name} was placed on {created}. "
            f"Payment status is {financial}. "
            f"Fulfillment status is {fulfillment}."
        )
        logger.info(f"[Shopify] Order {order_name} found: {fulfillment}")
        return status_text

    except ShopifyNotFoundError:
        return f"I could not find order {order_number} in our system."
    except ShopifyAuthError as e:
        logger.error(f"[Shopify] Auth error: {e}")
        return "I am having trouble accessing order information right now."
    except ShopifyAPIError as e:
        logger.error(f"[Shopify] API error: {e}")
        return "Order lookup is temporarily unavailable. Please try again in a moment."
    except Exception as e:
        logger.error(f"[Shopify] Unexpected error: {e}")
        return "I could not retrieve the order details right now."


async def find_orders_by_email(email: str) -> str:
    """
    Find orders associated with a customer email address.
    Returns a natural language summary for the LLM.
    """
    if not SHOPIFY_STORE or not SHOPIFY_CLIENT_ID or not SHOPIFY_CLIENT_SECRET:
        return "Order lookup is not available right now."

    try:
        data = await _get("/orders.json", params={
            "email": email,
            "status": "any",
            "limit": 5
        })

        orders = data.get("orders", [])
        if not orders:
            return f"I could not find any orders associated with {email}."

        summaries = []
        for order in orders[:3]:  # cap at 3 for voice readability
            name = order.get("name", "unknown")
            fulfillment = order.get("fulfillment_status") or "being processed"
            summaries.append(f"{name} is {fulfillment}")

        return "Here are your recent orders: " + ", ".join(summaries) + "."

    except ShopifyAPIError as e:
        logger.error(f"[Shopify] find_orders_by_email error: {e}")
        return "I could not retrieve orders for that email right now."


async def get_product_information(query: str) -> str:
    """
    Search for a product by title keyword.
    Returns a brief natural language description for the LLM.
    """
    if not SHOPIFY_STORE or not SHOPIFY_CLIENT_ID or not SHOPIFY_CLIENT_SECRET:
        return "Product information is not available right now."

    try:
        data = await _get("/products.json", params={
            "title": query,
            "limit": 3
        })

        products = data.get("products", [])
        if not products:
            return f"I could not find any products matching {query}."

        summaries = []
        for product in products[:2]:  # cap at 2 for voice
            title = product.get("title", "Unknown")
            variants = product.get("variants", [])
            price = variants[0].get("price", "unknown") if variants else "unknown"
            summaries.append(f"{title} starting at ₹{price}")

        return "We have: " + " and ".join(summaries) + "."

    except ShopifyAPIError as e:
        logger.error(f"[Shopify] get_product_information error: {e}")
        return "I could not retrieve product details right now."