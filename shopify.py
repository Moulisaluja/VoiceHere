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
TIMEOUT = httpx.Timeout(
    connect=1.0,
    read=3.0,
    write=3.0,
    pool=1.0,
)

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
    Extract the last 4 digits of an order number from caller's speech.
    Only accepts numeric input — rejects alphanumeric to force clean lookup.

    Handles:
    - Spoken digits: "three five six zero" → "3560"
    - Direct digits: "3560"
    - Rejects: "PTSD3560", "p t s d", any letters mixed in
    """
    if not text:
        return None

    word_to_digit = {
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
        "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"
    }

    filler = {
    "my", "order", "number", "is", "it", "the", "please", "sure",
    "okay", "yeah", "and", "with", "for", "a", "an", "no", "so",
    "i", "me", "to", "of", "hi", "hello", "its", "that", "digits",
    "last", "four", "digit", "are", "just", "here", "can", "you",
    "tell", "about", "what", "how", "when", "where", "track",
    "delivery", "return", "want", "need", "help", "check", "another"
    }

    text_lower = text.lower().strip()

    # First: direct 4-digit number already in text e.g. "3560"
    direct_match = re.search(r'\b(\d{4})\b', text_lower)
    if direct_match:
        result = direct_match.group(1)
        logger.info(f"[extract_order] Direct 4-digit match: {result}")
        return result

    # Second: reconstruct from spoken digit words
    tokens = text_lower.split()
    reconstructed = []
    found_letter = False

    for token in tokens:
        token_clean = token.strip(".,!?")
        if token_clean in filler:
            continue
        if token_clean in word_to_digit:
            reconstructed.append(word_to_digit[token_clean])
        elif token_clean.isdigit():
            reconstructed.append(token_clean)
        elif len(token_clean) == 1 and token_clean.isalpha():
            # Single letter — but only flag as letter-spelling if
            # it's a consonant (vowels like 'a' are common words)
            if token_clean not in ('a', 'i'):
                found_letter = True
                break
        elif token_clean.isalpha() and token_clean not in filler:
            # Multi-letter non-digit word — ignore, don't flag as letter
            # This prevents "zero", "five" etc from being caught here
            pass

    # If any letters found, return None — force agent to ask for digits only
    if found_letter:
        logger.info(f"[extract_order] Letters detected in input, rejecting: {text}")
        return None

    if reconstructed:
        result = "".join(reconstructed)
        # Only return if exactly 4 digits
        if len(result) == 4 and result.isdigit():
            logger.info(f"[extract_order] Reconstructed 4-digit: {result}")
            return result
        elif len(result) > 4:
            # Take last 4 digits if more were spoken
            result = result[-4:]
            logger.info(f"[extract_order] Trimmed to last 4 digits: {result}")
            return result

    return None
# ============================================================================
# BUSINESS FUNCTIONS — what llm.py actually calls
# ============================================================================

async def get_order_by_name(order_suffix: str) -> str:
    """
    Look up an order by its last 4 digits.
    Searches recent orders and matches by suffix since we only have partial ID.

    Args:
        order_suffix: Last 4 digits of order number e.g. "3560"

    Returns:
        Human-readable order status string
    """
    if not SHOPIFY_STORE or not SHOPIFY_CLIENT_ID or not SHOPIFY_CLIENT_SECRET:
        return "Order lookup is not available right now."

    try:
        # Fetch recent orders and match by suffix
        # Shopify doesn't support suffix search directly so we fetch recent ones
        data = await _get("/orders.json", params={
            "status": "any",
            "limit": 50  # fetch enough to find a suffix match
        })

        orders = data.get("orders", [])
        if not orders:
            return f"I could not find any order ending in {order_suffix}."

        # Match orders whose name ends with the 4-digit suffix
        matches = [
            o for o in orders
            if str(o.get("name", "")).strip().lstrip("#").endswith(order_suffix)
        ]

        if not matches:
            return (
                f"I could not find an order ending in {order_suffix} in our system. "
                "Could you double-check those last 4 digits?"
            )

        # If multiple matches, take the most recent
        order = matches[0]
        order_name = order.get("name", f"ending in {order_suffix}")
        financial = order.get("financial_status", "unknown")
        fulfillment = order.get("fulfillment_status") or "being processed"
        created = order.get("created_at", "")[:10]

        status_text = (
            f"Order {order_name} was placed on {created}. "
            f"Payment status is {financial}. "
            f"Fulfillment status is {fulfillment}."
        )
        logger.info(f"[Shopify] Order {order_name} found via suffix {order_suffix}: {fulfillment}")
        return status_text

    except ShopifyNotFoundError:
        return f"I could not find any order ending in {order_suffix}."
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