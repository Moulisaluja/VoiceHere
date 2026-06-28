import re
from datetime import datetime

def extract_order_number(text: str) -> str | None:
    """
    Extracts a 4 to 7 digit order number from the transcript text.
    Example: 'CBSP three five six zero' -> '3560'
    """
    if not text:
        return None
    # Matches any standalone 4 to 7 digit sequence
    match = re.search(r'\b\d{4,7}\b', text)
    return match.group(0) if match else None


def format_shopify_date(date_str: str) -> str:
    """Converts a Shopify ISO timestamp to a spoken friendly format like '28 June 2026'."""
    try:
        clean_date = date_str.split('T')[0]
        dt = datetime.strptime(clean_date, "%Y-%m-%d")
        return dt.strftime("%d %B %Y")
    except Exception:
        return "recently"


async def get_order_by_name(order_number: str) -> str:
    """
    Queries Shopify Admin API to find an order by its visible name string (e.g., #3560).
    """
    if not order_number:
        return "I couldn't verify that order number. Could you please repeat it?"

    clean_number = order_number.strip().lstrip('#')
    search_name = f"#{clean_number}"

    # Re-use your existing token generation pipeline
    try:
        token = await get_shopify_access_token()
    except Exception as e:
        logger.error(f"[Shopify] Token generation failed: {e}")
        return "I am having trouble accessing our order system right now. Please hold."

    url = f"https://{SHOPIFY_STORE}/admin/api/{SHOPIFY_API_VERSION}/orders.json"
    
    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            response = await client.get(
                url,
                headers={
                    "X-Shift-Access-Token": token,  # Matches your file's header structure
                    "X-Shopify-Access-Token": token,
                    "Content-Type": "application/json"
                },
                params={
                    "name": search_name,
                    "status": "any"
                }
            )
            
            if response.status_code != 200:
                logger.error(f"[Shopify] API Error {response.status_code}: {response.text[:100]}")
                return "I'm having trouble retrieving your order details right now."

            data = response.json()
            orders = data.get("orders", [])

            if not orders:
                return f"I couldn't find an order numbered {clean_number} in our system. Could you double check the number?"

            order = orders[0]
            created_at = order.get("created_at", "")
            spoken_date = format_shopify_date(created_at)
            
            financial_status = order.get("financial_status", "pending")
            fulfillment_status = order.get("fulfillment_status")

            # Conversationalize internal Shopify fulfillment states
            if fulfillment_status is None:
                status_text = "is currently being processed and prepared in our warehouse"
            elif fulfillment_status == "fulfilled":
                status_text = "has been fully shipped and successfully delivered to your address"
            elif fulfillment_status == "partial":
                status_text = "has partially shipped, and the remaining items are being packed"
            elif fulfillment_status == "restocked":
                status_text = "has been returned and restocked"
            else:
                status_text = f"status is currently showing as {fulfillment_status}"

            return f"Order number {clean_number} was placed on {spoken_date}. The payment status is {financial_status}, and the package {status_text}."

        except httpx.TimeoutException:
            logger.error("[Shopify] Request timed out")
            return "The connection to our order system timed out. Please try again in a second."
        except Exception as e:
            logger.error(f"[Shopify] Error looking up order: {e}")
            return "I ran into an internal error checking your order status."