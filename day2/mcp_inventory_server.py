"""
H2 — SUPPLY CHAIN: MCP Inventory Server

Standalone MCP server exposing inventory data.
Run this first, then run the agent.

Usage:
    python mcp_inventory_server.py
"""

import asyncio
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent


# ── Simulated inventory database ──────────────────────────────────────

INVENTORY = {
    "WH-CHI-01:Widget A": {"item": "Widget A", "qty": 450,  "unit": "pcs",  "reorder_point": 100},
    "WH-CHI-01:Widget B": {"item": "Widget B", "qty": 23,   "unit": "pcs",  "reorder_point": 50},
    "WH-DAL-01:Widget A": {"item": "Widget A", "qty": 200,  "unit": "pcs",  "reorder_point": 100},
    "WH-DAL-01:Gadget X": {"item": "Gadget X", "qty": 5,    "unit": "pcs",  "reorder_point": 20},
    "WH-ATL-01:Widget A": {"item": "Widget A", "qty": 0,    "unit": "pcs",  "reorder_point": 100},
    "WH-ATL-01:Gadget X": {"item": "Gadget X", "qty": 120,  "unit": "pcs",  "reorder_point": 20},
}


server = Server("inventory-mcp")


@server.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="get_inventory_level",
            description="Get current stock level for an item at a warehouse",
            inputSchema={
                "type": "object",
                "properties": {
                    "warehouse": {"type": "string", "description": "e.g. WH-CHI-01"},
                    "item": {"type": "string", "description": "e.g. Widget A"},
                },
                "required": ["warehouse", "item"],
            },
        ),
        Tool(
            name="search_inventory",
            description="Search inventory across all warehouses for an item",
            inputSchema={
                "type": "object",
                "properties": {
                    "item": {"type": "string"},
                },
                "required": ["item"],
            },
        ),
        Tool(
            name="request_restock",
            description="Request a restock for a given item at a warehouse",
            inputSchema={
                "type": "object",
                "properties": {
                    "warehouse": {"type": "string"},
                    "item": {"type": "string"},
                    "quantity": {"type": "integer"},
                },
                "required": ["warehouse", "item", "quantity"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, args: dict) -> list[TextContent]:
    if name == "get_inventory_level":
        key = f"{args['warehouse']}:{args['item']}"
        data = INVENTORY.get(key)
        if not data:
            return [TextContent(type="text", text=f"Not found: {args['item']} @ {args['warehouse']}")]
        return [TextContent(type="text", text=str(data))]

    elif name == "search_inventory":
        results = {k: v for k, v in INVENTORY.items()
                   if v["item"].lower() == args["item"].lower()}
        if not results:
            return [TextContent(type="text", text=f"No results for '{args['item']}'")]
        return [TextContent(type="text", text=str(results))]

    elif name == "request_restock":
        msg = f"Restock submitted: {args['quantity']}x {args['item']} → {args['warehouse']} (ETA 48h)"
        return [TextContent(type="text", text=msg)]

    return [TextContent(type="text", text=f"Unknown tool: {name}")]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream, write_stream,
            server.create_initialization_options()
        )

if __name__ == "__main__":
    asyncio.run(main())
