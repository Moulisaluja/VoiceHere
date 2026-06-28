"""
Shopify Admin API client.
Handles authentication and API requests to Shopify.
Automatically generates access tokens from Client ID/Secret on each API call.
"""

import httpx
from config import SHOPIFY_STORE, SHOPIFY_CLIENT_ID, SHOPIFY_CLIENT_SECRET

# Shopify API version (matches your webhooks configuration)
SHOPIFY_API_VERSION = "2026-04"


# async def get_shopify_access_token() -> str:
#     """
#     Generate Shopify Admin API access token from Client ID and Secret.
#     Called automatically before each API request.
    
#     Returns:
#         Access token starting with 'shpat_'
    
#     Raises:
#         httpx.HTTPError: If token generation fails
#     """
#     async with httpx.AsyncClient() as client:
#         response = await client.post(
#             f"https://{SHOPIFY_STORE}/admin/oauth/access_token",
#             json={
#                 "client_id": SHOPIFY_CLIENT_ID,
#                 "client_secret": SHOPIFY_CLIENT_SECRET,
#                 "grant_type": "client_credentials"
#             }
#         )
        
#         response.raise_for_status()
#         data = response.json()
#         return data["access_token"]
async def get_shopify_access_token() -> str:
    """
    Generate Shopify Admin API access token from Client ID and Secret.
    """
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"https://{SHOPIFY_STORE}/admin/oauth/access_token",
            json={
                "client_id": SHOPIFY_CLIENT_ID,
                "client_secret": SHOPIFY_CLIENT_SECRET,
                "grant_type": "client_credentials"
            }
        )
        
        response.raise_for_status()


async def get_orders(limit: int = 10) -> list:
    """
    Fetch recent orders from Shopify.
    Used by voice agent to look up order status by caller.
    
    Args:
        limit: Number of orders to fetch (default 10)
    
    Returns:
        List of order dictionaries from Shopify
    
    Example response:
        [
            {
                "id": 1234567890,
                "name": "#1001",
                "email": "customer@example.com",
                "created_at": "2026-06-21T10:00:00Z",
                "financial_status": "paid",
                "fulfillment_status": "fulfilled",
                "total_price": "1999.00",
                "currency": "INR",
                "line_items": [...]
            }
        ]
    """
    token = await get_shopify_access_token()
    
    async with httpx.AsyncClient() as client:
        response = await client.get(
            f"https://{SHOPIFY_STORE}/admin/api/{SHOPIFY_API_VERSION}/orders.json",
            headers={
                "X-Shopify-Access-Token": token,
                "Content-Type": "application/json"
            },
            params={
                "limit": limit,
                "status": "any"  # Get all statuses (pending, fulfilled, cancelled, etc.)
            }
        )
        
        response.raise_for_status()
        data = response.json()
        return data.get("orders", [])


async def get_order_by_id(order_id: str) -> dict:
    """
    Fetch specific order details by order ID.
    Used to get detailed info when caller asks about a specific order.
    
    Args:
        order_id: Shopify order ID (numeric string or integer)
    
    Returns:
        Order dictionary from Shopify with full details including line items
    
    Raises:
        httpx.HTTPError: If order not found or API error occurs
    """
    token = await get_shopify_access_token()
    
    async with httpx.AsyncClient() as client:
        response = await client.get(
            f"https://{SHOPIFY_STORE}/admin/api/{SHOPIFY_API_VERSION}/orders/{order_id}.json",
            headers={
                "X-Shopify-Access-Token": token,
                "Content-Type": "application/json"
            }
        )
        
        response.raise_for_status()
        data = response.json()
        return data.get("order", {})


async def get_products(limit: int = 10) -> list:
    """
    Fetch products from Shopify.
    Used by voice agent to check inventory and product details.
    
    Args:
        limit: Number of products to fetch (default 10)
    
    Returns:
        List of product dictionaries from Shopify
    
    Example response:
        [
            {
                "id": 9876543210,
                "title": "Wireless Earbuds",
                "vendor": "ElectroTech",
                "variants": [...],
                "images": [...],
                "created_at": "2026-01-15T08:30:00Z"
            }
        ]
    """
    token = await get_shopify_access_token()
    
    async with httpx.AsyncClient() as client:
        response = await client.get(
            f"https://{SHOPIFY_STORE}/admin/api/{SHOPIFY_API_VERSION}/products.json",
            headers={
                "X-Shopify-Access-Token": token,
                "Content-Type": "application/json"
            },
            params={
                "limit": limit
            }
        )
        
        response.raise_for_status()
        data = response.json()
        return data.get("products", [])


async def get_product_by_id(product_id: str) -> dict:
    """
    Fetch specific product details by product ID.
    
    Args:
        product_id: Shopify product ID (numeric string or integer)
    
    Returns:
        Product dictionary from Shopify with variants, images, and all details
    
    Raises:
        httpx.HTTPError: If product not found or API error occurs
    """
    token = await get_shopify_access_token()
    
    async with httpx.AsyncClient() as client:
        response = await client.get(
            f"https://{SHOPIFY_STORE}/admin/api/{SHOPIFY_API_VERSION}/products/{product_id}.json",
            headers={
                "X-Shopify-Access-Token": token,
                "Content-Type": "application/json"
            }
        )
        
        response.raise_for_status()
        data = response.json()
        return data.get("product", {})
