"""
H2 — SUPPLY CHAIN: LangGraph agent that connects to the MCP inventory server
and fulfills warehouse restock requests.

Usage:
    Terminal 1:  python mcp_inventory_server.py
    Terminal 2:  python h2_supply_chain_agent.py
"""

import asyncio
import json
from dataclasses import dataclass, field
from typing import Literal

from langgraph.graph import StateGraph, END
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


# ── State ─────────────────────────────────────────────────────────────

@dataclass
class InventoryState:
    query: str = ""
    warehouse: str = ""
    item: str = ""
    result: str = ""
    restock_qty: int = 0
    status: str = "pending"   # pending → checked → needs_restock | stocked → restock_requested


# ── MCP Client ────────────────────────────────────────────────────────

class MCPAgent:
    def __init__(self):
        self.server_params = StdioServerParameters(
            command="python",
            args=["mcp_inventory_server.py"],
        )

    async def __aenter__(self):
        self.ctx = stdio_client(self.server_params)
        streams = await self.ctx.__aenter__()
        self.session = await ClientSession(*streams).__aenter__()
        await self.session.initialize()
        return self

    async def __aexit__(self, *args):
        await self.session.__aexit__(*args)
        await self.ctx.__aexit__(*args)

    async def check(self, state: InventoryState) -> dict:
        print(f"[MCP] get_inventory_level(warehouse={state.warehouse!r}, item={state.item!r})")
        result = await self.session.call_tool("get_inventory_level", {
            "warehouse": state.warehouse, "item": state.item,
        })
        text = result.content[0].text
        data = eval(text)  # safe for demo
        print(f"  → {text}")
        if data["qty"] < data["reorder_point"]:
            restock = data["reorder_point"] * 2
            return {"result": text, "restock_qty": restock, "status": "needs_restock"}
        return {"result": text, "status": "stocked"}

    async def restock(self, state: InventoryState) -> dict:
        print(f"[MCP] request_restock(qty={state.restock_qty}, item={state.item!r}, wh={state.warehouse!r})")
        result = await self.session.call_tool("request_restock", {
            "warehouse": state.warehouse,
            "item": state.item,
            "quantity": state.restock_qty,
        })
        print(f"  → {result.content[0].text}")
        return {"result": result.content[0].text, "status": "restock_requested"}

    async def search(self, state: InventoryState) -> dict:
        print(f"[MCP] search_inventory(item={state.item!r})")
        result = await self.session.call_tool("search_inventory", {"item": state.item})
        return {"result": result.content[0].text, "status": "checked"}


# ── Router ────────────────────────────────────────────────────────────

def route(state: InventoryState) -> Literal["check", "restock", END]:
    if state.status == "pending":
        return "check"
    elif state.status == "needs_restock":
        return "restock"
    return END


# ── Run ───────────────────────────────────────────────────────────────

async def main():
    async with MCPAgent() as agent:
        builder = StateGraph(InventoryState)
        builder.add_node("check", agent.check)
        builder.add_node("restock", agent.restock)
        builder.set_conditional_entry_point(route)
        builder.add_conditional_edges("check", route)
        builder.add_conditional_edges("restock", route)
        graph = builder.compile()

        state = InventoryState(
            query="Check Widget B at Chicago warehouse and restock if needed",
            warehouse="WH-CHI-01",
            item="Widget B",
        )

        final = await graph.ainvoke(state)

        print("\n════════════════════════════════")
        print(f"Query:  {final.query}")
        print(f"Status: {final.status}")
        print(f"Result: {final.result}")
        print("════════════════════════════════")


if __name__ == "__main__":
    asyncio.run(main())
