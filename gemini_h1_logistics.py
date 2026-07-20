"""
Gemini H1 — LOGISTICS: Trace the agent loop on a shipment query.

Uses real Gemini function calling instead of a simulated LLM.
Run: set GEMINI_API_KEY=your_key && python gemini_h1_logistics.py
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))

if not os.environ.get("GEMINI_API_KEY"):
    print("ERROR: Set GEMINI_API_KEY environment variable first.")
    print("  Windows: $env:GEMINI_API_KEY='your-key'")
    print("  or: set GEMINI_API_KEY=your-key")
    sys.exit(1)

from gemini_framework import Tool, GeminiAgent

# ── Shipment data ──────────────────────────────────────────────

SHIPMENTS = {
    "SHIP-8842": {"status": "in_transit", "location": "Memphis hub",
                   "last_scan": "2026-07-17 14:32",
                   "origin": "Chicago, IL", "destination": "Miami, FL"},
    "SHIP-1024": {"status": "delivered", "location": "Front porch",
                   "last_scan": "2026-07-16 09:15",
                   "origin": "Portland, OR", "destination": "Austin, TX"},
    "SHIP-5531": {"status": "pending", "location": "Sorting center",
                   "last_scan": "2026-07-18 06:00",
                   "origin": "New York, NY", "destination": "Seattle, WA"},
}

def _lookup_shipment(args: dict) -> dict:
    s = SHIPMENTS.get(args["shipment_id"])
    return dict(s) if s else {"error": f"shipment {args['shipment_id']} not found"}

def _get_eta(args: dict) -> dict:
    eta = {"SHIP-8842": "2026-07-19", "SHIP-1024": "delivered", "SHIP-5531": "2026-07-22"}
    return {"estimated_delivery": eta.get(args["shipment_id"], "unknown")}

def _submit_tracking(args: dict) -> dict:
    return {"tracking_requested": True, "shipment_id": args["shipment_id"],
            "message": "You will receive updates at every scan point."}


# ── Tool definitions ──────────────────────────────────────────

tool_lookup = Tool(
    name="lookup_shipment",
    description="Look up the current status and location of a shipment by its ID",
    input_schema={"type": "object", "properties": {
        "shipment_id": {"type": "string", "pattern": r"^SHIP-\d{4}$",
                        "description": "e.g. SHIP-8842"},
    }, "required": ["shipment_id"]},
    output_schema={"type": "object"},
    fn=_lookup_shipment, timeout_s=3, cost_budget=0.01,
)

tool_eta = Tool(
    name="get_estimated_delivery",
    description="Get the estimated delivery date for a shipment",
    input_schema={"type": "object", "properties": {
        "shipment_id": {"type": "string", "pattern": r"^SHIP-\d{4}$"},
    }, "required": ["shipment_id"]},
    output_schema={"type": "object"},
    fn=_get_eta, timeout_s=3, cost_budget=0.01,
)

tool_tracking = Tool(
    name="submit_tracking_request",
    description="Request real-time tracking notifications for a shipment",
    input_schema={"type": "object", "properties": {
        "shipment_id": {"type": "string", "pattern": r"^SHIP-\d{4}$"},
        "email": {"type": "string"},
    }, "required": ["shipment_id"]},
    output_schema={"type": "object"},
    fn=_submit_tracking, timeout_s=5, cost_budget=0.02,
)


# ── Run ────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  GEMINI H1 — LOGISTICS: Trace the Agent Loop")
    print("=" * 60)

    agent = GeminiAgent(
        tools=[tool_lookup, tool_eta, tool_tracking],
        system="You are a logistics assistant. Help users track their shipments.",
        max_turns=6,
    )

    result = agent.run("Where is my package SHIP-8842? When will it arrive?")

    print(f"\n{'='*60}")
    print("  FULL RESULT")
    print(f"{'='*60}")
    print(f"  Final response: {result['response']}")
    print(f"  LM calls:       {result['lm_calls']}")
    print(f"  Tool calls:     {result['tool_calls_count']}")
    print(f"  Duration:       {result['duration_ms']} ms")
    print(f"\n  Turn trace:")
    for t in result["turns"]:
        print(f"    Turn {t['index']}: {t['text'] or '(function call)'}")
        for tn, args in t.get("tool_calls", []):
            print(f"      -> {tn}({json.dumps(args)})")
    print(f"{'='*60}")
