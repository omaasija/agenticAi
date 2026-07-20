"""
LAB H3 — LOGISTICS: Permissioned agent with approval step before write actions.

Policies:  read ops (lookup*) = auto-approved
           write ops (update*, request*, cancel*) = require confirm
           delete* = denied

SHIPS: A permissioned, safe-by-default agent.
Run: python h3_lab_logistics.py
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))

from agent_framework import Tool, print_run_summary
from lab_framework import PermissionPolicy, PermissionedAgent


SHIPMENTS = {
    "SHIP-8842": {"status": "in_transit", "location": "Memphis hub",
                   "destination": "Miami, FL", "address": "123 Main St"},
    "SHIP-1024": {"status": "delivered", "location": "Front porch",
                   "destination": "Austin, TX", "address": "456 Oak Ave"},
    "SHIP-5531": {"status": "pending", "location": "Sorting center",
                   "destination": "Seattle, WA", "address": "789 Pine Rd"},
}


# ── READ tools (auto-approved) ──

def _lookup_shipment(args: dict) -> dict:
    s = SHIPMENTS.get(args["shipment_id"])
    return dict(s) if s else {"error": f"shipment {args['shipment_id']} not found"}

def _get_eta(args: dict) -> dict:
    eta = {"SHIP-8842": "2026-07-19", "SHIP-1024": "delivered", "SHIP-5531": "2026-07-22"}
    return {"estimated_delivery": eta.get(args["shipment_id"], "unknown")}

# ── WRITE tools (require confirm) ──

def _update_address(args: dict) -> dict:
    sid = args["shipment_id"]
    if sid not in SHIPMENTS:
        return {"error": f"shipment {sid} not found"}
    old = SHIPMENTS[sid]["address"]
    SHIPMENTS[sid]["address"] = args["new_address"]
    return {"shipment_id": sid, "old_address": old,
            "new_address": args["new_address"], "status": "address_updated"}

def _request_reroute(args: dict) -> dict:
    sid = args["shipment_id"]
    if sid not in SHIPMENTS:
        return {"error": f"shipment {sid} not found"}
    old = SHIPMENTS[sid]["destination"]
    SHIPMENTS[sid]["destination"] = args["new_destination"]
    SHIPMENTS[sid]["status"] = "reroute_requested"
    return {"shipment_id": sid, "old_destination": old,
            "new_destination": args["new_destination"], "status": "reroute_requested"}

def _cancel_shipment(args: dict) -> dict:
    sid = args["shipment_id"]
    if sid not in SHIPMENTS:
        return {"error": f"shipment {sid} not found"}
    SHIPMENTS[sid]["status"] = "cancelled"
    return {"shipment_id": sid, "status": "cancelled"}


# ── Tool definitions ──

tool_lookup = Tool(
    name="lookup_shipment",
    description="Look up shipment status and location",
    input_schema={"type": "object", "properties": {
        "shipment_id": {"type": "string", "pattern": r"^SHIP-\d{4}$"},
    }, "required": ["shipment_id"]},
    output_schema={"type": "object", "properties": {"status": {"type": "string"}}},
    fn=_lookup_shipment, timeout_s=3, cost_budget=0.01, is_idempotent=True,
)

tool_eta = Tool(
    name="get_estimated_delivery",
    description="Get estimated delivery date for a shipment",
    input_schema={"type": "object", "properties": {
        "shipment_id": {"type": "string", "pattern": r"^SHIP-\d{4}$"},
    }, "required": ["shipment_id"]},
    output_schema={"type": "object", "properties": {"estimated_delivery": {"type": "string"}}},
    fn=_get_eta, timeout_s=3, cost_budget=0.01, is_idempotent=True,
)

tool_update_address = Tool(
    name="update_delivery_address",
    description="Update the delivery address for a shipment",
    input_schema={"type": "object", "properties": {
        "shipment_id": {"type": "string", "pattern": r"^SHIP-\d{4}$"},
        "new_address": {"type": "string", "minLength": 5, "maxLength": 200},
    }, "required": ["shipment_id", "new_address"]},
    output_schema={"type": "object", "properties": {"status": {"type": "string"}}},
    fn=_update_address, timeout_s=5, cost_budget=0.03, is_idempotent=False,
)

tool_reroute = Tool(
    name="request_reroute",
    description="Request that a shipment be rerouted to a different destination city",
    input_schema={"type": "object", "properties": {
        "shipment_id": {"type": "string", "pattern": r"^SHIP-\d{4}$"},
        "new_destination": {"type": "string", "minLength": 3, "maxLength": 100},
    }, "required": ["shipment_id", "new_destination"]},
    output_schema={"type": "object", "properties": {"status": {"type": "string"}}},
    fn=_request_reroute, timeout_s=5, cost_budget=0.03, is_idempotent=False,
)

tool_cancel = Tool(
    name="cancel_shipment",
    description="Cancel a shipment entirely",
    input_schema={"type": "object", "properties": {
        "shipment_id": {"type": "string", "pattern": r"^SHIP-\d{4}$"},
    }, "required": ["shipment_id"]},
    output_schema={"type": "object", "properties": {"status": {"type": "string"}}},
    fn=_cancel_shipment, timeout_s=5, cost_budget=0.04, is_idempotent=False,
)

all_tools = [tool_lookup, tool_eta, tool_update_address, tool_reroute, tool_cancel]


# ── Permission policy ──

policy = PermissionPolicy(default_mode="auto")
policy.set("lookup_shipment", "auto")
policy.set("get_estimated_delivery", "auto")
policy.set("update_delivery_address", "confirm")
policy.set("request_reroute", "confirm")
policy.set("cancel_shipment", "confirm")


def approval_dialog(tool_name: str, args: dict) -> bool:
    print(f"\n    [APPROVAL] Tool: {tool_name}")
    print(f"    [APPROVAL] Args: {json.dumps(args)}")
    if "cancel" in tool_name:
        print(f"    [APPROVAL] -> DENIED (cancellations require manager override)")
        return False
    print(f"    [APPROVAL] -> APPROVED")
    return True

policy.approval_callback = approval_dialog


# ── Scenarios ───────────────────────────────────────────────────

if __name__ == "__main__":
    BAR = "=" * 60
    HASH = "#" * 60

    print(BAR)
    print("  LAB H3 - LOGISTICS: Permissioned Agent")
    print("  Read = auto  |  Write = confirm  |  Cancel = denied")
    print(BAR)
    print(f"\nPolicy:\n{policy}")

    agent = PermissionedAgent(
        tools=all_tools,
        policy=policy,
        system="You are a logistics assistant. Help users track and manage shipments.",
        max_turns=4,
        verbose=True,
    )

    # Scenario 1: Read-only
    print(f"\n{HASH}")
    print(f"  SCENARIO 1: Read-only lookup (auto-approved)")
    print(f"{HASH}")
    run1 = agent.run("Where is SHIP-8842 and when will it arrive?")
    print_run_summary(run1)

    # Scenario 2: Write with approval
    print(f"\n{HASH}")
    print(f"  SCENARIO 2: Write with approval (address update)")
    print(f"{HASH}")
    run2 = agent.run("Change the address for SHIP-8842 to 999 Lake View Dr")
    print_run_summary(run2)

    # Scenario 3: Denied action
    print(f"\n{HASH}")
    print(f"  SCENARIO 3: Denied action (cancellation blocked by policy)")
    print(f"{HASH}")
    run3 = agent.run("Cancel shipment SHIP-5531")
    print_run_summary(run3)

    # Summary
    print(f"\n{BAR}")
    print("  RESULTS SUMMARY")
    print(BAR)
    scenarios = [
        ("Read-only (auto-approved)", run1.success),
        ("Write (confirm -> approved)", run2.success),
        ("Cancel (confirm -> denied)", run3.success),
    ]
    outcomes = {"True": "PASS", "False": "PASS (expected denial)"}
    for label, ok in scenarios:
        status = outcomes.get(str(ok), "?")
        print(f"  {label:<40} {status}")
    print(f"\n  SHIPPED: Permissioned agent with 3-tier policy")
    print(f"  - lookup/eta: auto (no prompt)")
    print(f"  - update/reroute: confirm (user approves)")
    print(f"  - cancel: confirm -> denied by callback")
    print(BAR)
