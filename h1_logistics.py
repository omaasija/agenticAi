"""
H1 — LOGISTICS: Trace the agent loop step-by-step on a shipment query.

Every perceive → reason → act → observe turn is logged to stdout.
Run with:  python h1_logistics.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from agent_framework import Tool, Agent, print_run_summary

# ── Tool implementations (backed by fake data) ──────────────────

SHIPMENTS = {
    "SHIP-8842": {
        "status": "in_transit",
        "location": "Memphis hub",
        "last_scan": "2026-07-17 14:32",
        "origin": "Chicago, IL",
        "destination": "Miami, FL",
    },
    "SHIP-1024": {
        "status": "delivered",
        "location": "Front porch",
        "last_scan": "2026-07-16 09:15",
        "origin": "Portland, OR",
        "destination": "Austin, TX",
    },
    "SHIP-5531": {
        "status": "pending",
        "location": "Sorting center",
        "last_scan": "2026-07-18 06:00",
        "origin": "New York, NY",
        "destination": "Seattle, WA",
    },
}

def _lookup_shipment(args: dict) -> dict:
    sid = args["shipment_id"]
    record = SHIPMENTS.get(sid)
    if not record:
        return {"error": f"shipment {sid} not found"}
    return dict(record)

def _estimated_delivery(args: dict) -> dict:
    sid = args["shipment_id"]
    origin = args.get("origin", "unknown")
    if sid not in SHIPMENTS:
        return {"error": f"shipment {sid} not found"}
    # Fake ETA logic
    eta_map = {
        "SHIP-8842": "2026-07-19",
        "SHIP-1024": "2026-07-16 (delivered)",
        "SHIP-5531": "2026-07-22",
    }
    return {"estimated_delivery": eta_map.get(sid, "unknown"),
            "note": f"from {origin}"}

def _submit_tracking_request(args: dict) -> dict:
    sid = args["shipment_id"]
    email = args.get("email", "customer@example.com")
    return {
        "tracking_requested": True,
        "shipment_id": sid,
        "email": email,
        "message": "You will receive updates at every scan point.",
    }

# ── Tool definitions with JSON-Schema ──────────────────────────

tool_lookup_shipment = Tool(
    name="lookup_shipment",
    description="Look up the current status and location of a shipment by its ID",
    input_schema={
        "type": "object",
        "properties": {
            "shipment_id": {
                "type": "string",
                "pattern": r"^SHIP-\d{4}$",
                "description": "Shipment tracking ID, e.g. SHIP-8842",
            }
        },
        "required": ["shipment_id"],
    },
    output_schema={
        "type": "object",
        "properties": {
            "status": {"type": "string"},
            "location": {"type": "string"},
            "last_scan": {"type": "string"},
        },
    },
    fn=_lookup_shipment,
    timeout_s=3,
    cost_budget=0.01,
    is_idempotent=True,
)

tool_estimated_delivery = Tool(
    name="get_estimated_delivery",
    description="Get the estimated delivery date for a shipment",
    input_schema={
        "type": "object",
        "properties": {
            "shipment_id": {
                "type": "string",
                "pattern": r"^SHIP-\d{4}$",
            },
            "origin": {
                "type": "string",
                "description": "Current location / origin city",
            },
        },
        "required": ["shipment_id"],
    },
    output_schema={
        "type": "object",
        "properties": {
            "estimated_delivery": {"type": "string"},
        },
    },
    fn=_estimated_delivery,
    timeout_s=3,
    cost_budget=0.01,
    is_idempotent=True,
)

tool_submit_tracking = Tool(
    name="submit_tracking_request",
    description="Request real-time tracking notifications for a shipment",
    input_schema={
        "type": "object",
        "properties": {
            "shipment_id": {
                "type": "string",
                "pattern": r"^SHIP-\d{4}$",
            },
            "email": {
                "type": "string",
                "maxLength": 120,
            },
        },
        "required": ["shipment_id"],
    },
    output_schema={
        "type": "object",
        "properties": {
            "tracking_requested": {"type": "boolean"},
            "message": {"type": "string"},
        },
    },
    fn=_submit_tracking_request,
    timeout_s=5,
    cost_budget=0.02,
    is_idempotent=False,
)


# ── Run ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    agent = Agent(
        tools=[tool_lookup_shipment, tool_estimated_delivery, tool_submit_tracking],
        system="You are a logistics assistant. Help users track their shipments.",
        max_turns=5,
        verbose=True,
    )

    run = agent.run("Where is my package #SHIP-8842? When will it arrive?")
    print_run_summary(run)

    print("\n" + "=" * 60)
    print("STEP-BY-STEP TRACE (from Turn objects):")
    print("=" * 60)
    for turn in run.turns:
        print(f"\n  Turn {turn.index}")
        print(f"    Perceive / Reason: {turn.thought}")
        for tool_name, args in turn.tool_calls:
            print(f"    Act:              {tool_name}({args})")
        for obs in turn.observations:
            print(f"    Observe:          result={obs.result}")
            if obs.errors:
                print(f"    Errors:           {obs.errors}")
            print(f"    (took {obs.duration_ms}ms, cost ${obs.token_cost:.4f})")
        if turn.response:
            print(f"    Respond:          {turn.response}")
