"""
H2 — SUPPLY CHAIN: Expose an internal inventory API as an MCP server
and let a LangGraph agent call it to fulfill warehouse requests.

SHIPS AS: Two files — mcp_inventory_server.py (standalone MCP server)
+ agent.py (LangGraph agent that connects to it).
"""

# ═══════════════════════════════════════════════════════════════════════
# mcp_inventory_server.py  —  MCP Server (run this first)
# ═══════════════════════════════════════════════════════════════════════

INVENTORY_SERVER_CODE = r'''
"""
Standalone MCP server exposing inventory data.
Run:  python mcp_inventory_server.py
"""

import asyncio
from mcp.server import Server, stdio_server
from mcp.types import Tool, TextContent


# ── In-memory inventory ───────────────────────────────────────────────

INVENTORY = {
    "WH-CHI-01": {"item": "Widget A", "qty": 450,  "unit": "pcs",  "reorder_point": 100},
    "WH-CHI-01": {"item": "Widget B", "qty": 23,   "unit": "pcs",  "reorder_point": 50},
    "WH-DAL-01": {"item": "Widget A", "qty": 200,  "unit": "pcs",  "reorder_point": 100},
    "WH-DAL-01": {"item": "Gadget X", "qty": 5,    "unit": "pcs",  "reorder_point": 20},
    "WH-ATL-01": {"item": "Widget A", "qty": 0,    "unit": "pcs",  "reorder_point": 100},
    "WH-ATL-01": {"item": "Gadget X", "qty": 120,  "unit": "pcs",  "reorder_point": 20},
}

# Normalize key structure
INV_INDEX = {}
for wh, data in INVENTORY.items():
    key = f"{wh}:{data['item']}"
    INV_INDEX[key] = data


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
                    "warehouse": {"type": "string", "description": "Warehouse code e.g. WH-CHI-01"},
                    "item":      {"type": "string", "description": "Item name e.g. Widget A"},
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
                    "item": {"type": "string", "description": "Item name to search"},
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
                    "item":      {"type": "string"},
                    "quantity":  {"type": "integer"},
                },
                "required": ["warehouse", "item", "quantity"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, args: dict) -> list[TextContent]:
    if name == "get_inventory_level":
        key = f"{args['warehouse']}:{args['item']}"
        data = INV_INDEX.get(key)
        if not data:
            return [TextContent(type="text", text=f"Item '{args['item']}' not found at {args['warehouse']}")]
        return [TextContent(type="text", text=str(data))]

    elif name == "search_inventory":
        results = {k: v for k, v in INV_INDEX.items() if v["item"].lower() == args["item"].lower()}
        if not results:
            return [TextContent(type="text", text=f"No inventory found for '{args['item']}'")]
        return [TextContent(type="text", text=str(results))]

    elif name == "request_restock":
        wh, item, qty = args["warehouse"], args["item"], args["quantity"]
        # Simulate restock request submission
        return [TextContent(type="text", text=f"Restock request submitted: {qty} x {item} → {wh} (ETA 48h)")]

    return [TextContent(type="text", text=f"Unknown tool: {name}")]


async def main():
    async with stdio_server() as streams:
        await server.run(streams.read, streams.write, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
'''

# ═══════════════════════════════════════════════════════════════════════
# agent.py  —  LangGraph agent connected to MCP server
# ═══════════════════════════════════════════════════════════════════════

AGENT_CODE = r'''
"""
LangGraph agent that connects to the inventory MCP server
via the mcp Python client SDK and fulfills warehouse requests.
"""

import asyncio
import json
from dataclasses import dataclass, field
from typing import Literal

from langgraph.graph import StateGraph, END
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


@dataclass
class InventoryState:
    query: str = ""
    warehouse: str = ""
    item: str = ""
    result: str = ""
    restock_qty: int = 0
    status: str = "pending"


class MCPAgent:
    """Agent that connects to the MCP server and exposes tools as LangGraph nodes."""

    def __init__(self):
        self.server_params = StdioServerParameters(
            command="python",
            args=["mcp_inventory_server.py"],
        )
        self.session: ClientSession | None = None
        self._ctx = None

    async def connect(self):
        ctx = stdio_client(self.server_params)
        self._ctx = ctx
        streams = await ctx.__aenter__()
        self.session = await ClientSession(*streams).__aenter__()
        await self.session.initialize()

    async def disconnect(self):
        if self.session:
            await self.session.__aexit__(None, None, None)
        if self._ctx:
            await self._ctx.__aexit__(None, None, None)

    async def check_inventory(self, state: InventoryState) -> dict:
        print(f"[MCP] Checking inventory: {state.item} @ {state.warehouse}")
        result = await self.session.call_tool("get_inventory_level", {
            "warehouse": state.warehouse,
            "item": state.item,
        })
        text = result.content[0].text
        print(f"  → {text}")
        data = eval(text)  # safe here — demo only
        if data["qty"] < data["reorder_point"]:
            restock = data["reorder_point"] * 2
            return {"result": text, "restock_qty": restock, "status": "needs_restock"}
        return {"result": text, "status": "stocked"}

    async def request_restock(self, state: InventoryState) -> dict:
        print(f"[MCP] Requesting restock: {state.restock_qty} x {state.item} → {state.warehouse}")
        result = await self.session.call_tool("request_restock", {
            "warehouse": state.warehouse,
            "item": state.item,
            "quantity": state.restock_qty,
        })
        print(f"  → {result.content[0].text}")
        return {"result": result.content[0].text, "status": "restock_requested"}


def router(state: InventoryState) -> Literal["check", "restock", "__end__"]:
    if state.status == "pending":
        return "check"
    elif state.status == "needs_restock":
        return "restock"
    return "__end__"


async def run():
    agent = MCPAgent()
    await agent.connect()

    builder = StateGraph(InventoryState)
    builder.add_node("check", lambda s: await agent.check_inventory(s))
    builder.add_node("restock", lambda s: await agent.request_restock(s))
    builder.set_conditional_entry_point(router)
    builder.add_conditional_edges("check", router)
    builder.add_conditional_edges("restock", router)
    graph = builder.compile()

    state = InventoryState(
        query="Check Widget A at Chicago warehouse",
        warehouse="WH-CHI-01",
        item="Widget A",
    )
    final = await graph.ainvoke(state)

    print("\n════════════════════════════════")
    print(f"Query:  {final.query}")
    print(f"Status: {final.status}")
    print(f"Result: {final.result}")
    print("════════════════════════════════")

    await agent.disconnect()


if __name__ == "__main__":
    asyncio.run(run())
'''

# ═══════════════════════════════════════════════════════════════════════
# Single-entry launcher
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys, subprocess, time

    if len(sys.argv) > 1 and sys.argv[1] == "server":
        exec(INVENTORY_SERVER_CODE)
    elif len(sys.argv) > 1 and sys.argv[1] == "agent":
        exec(AGENT_CODE)
    else:
        print("Usage:")
        print("  python h2_supply_chain_mcp.py server    # Start MCP server")
        print("  python h2_supply_chain_mcp.py agent     # Run LangGraph agent")
        print()
        print("In production, split into two files:\n")
        print("  mcp_inventory_server.py  (standalone MCP server)")
        print("  agent.py                 (LangGraph agent with MCP client)")
