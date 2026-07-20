"""
Gemini LAB H3 — LOGISTICS: Permissioned agent with approval gates.

Read ops = auto-approved. Write ops = approval callback required.
Cancellations = denied by policy. All tool decisions via Gemini.
Run: set GEMINI_API_KEY=your_key && python gemini_h3_lab_logistics.py
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))

if not os.environ.get("GEMINI_API_KEY"):
    print("ERROR: Set GEMINI_API_KEY environment variable first.")
    sys.exit(1)

from gemini_framework import Tool

SHIPMENTS = {
    "SHIP-8842": {"status": "in_transit", "location": "Memphis hub",
                   "destination": "Miami, FL", "address": "123 Main St"},
    "SHIP-1024": {"status": "delivered", "location": "Front porch",
                   "destination": "Austin, TX", "address": "456 Oak Ave"},
    "SHIP-5531": {"status": "pending", "location": "Sorting center",
                   "destination": "Seattle, WA", "address": "789 Pine Rd"},
}

# ── Permission policy ──────────────────────────────────────────

POLICY = {
    "lookup_shipment": "auto",
    "get_estimated_delivery": "auto",
    "update_delivery_address": "confirm",
    "request_reroute": "confirm",
    "cancel_shipment": "confirm",
}

def check_permission(tool_name: str, args: dict) -> tuple[bool, str]:
    mode = POLICY.get(tool_name, "auto")
    if mode == "auto":
        return True, "auto-approved"
    if mode == "confirm":
        # Simulated approval callback
        if "cancel" in tool_name:
            print(f"    [GATE] DENIED: {tool_name}({json.dumps(args)})")
            print(f"    [GATE] Cancellations require manager override.")
            return False, "denied: cancellations require manager override"
        print(f"    [GATE] APPROVED: {tool_name}({json.dumps(args)})")
        return True, "approved"
    return False, f"denied by policy (mode={mode})"


# ── Tool implementations ───────────────────────────────────────

def _lookup(args: dict) -> dict:
    s = SHIPMENTS.get(args["shipment_id"])
    return dict(s) if s else {"error": "not found"}

def _eta(args: dict) -> dict:
    eta = {"SHIP-8842": "2026-07-19", "SHIP-1024": "delivered", "SHIP-5531": "2026-07-22"}
    return {"estimated_delivery": eta.get(args["shipment_id"], "unknown")}

def _update_addr(args: dict) -> dict:
    s = SHIPMENTS.get(args["shipment_id"])
    if not s: return {"error": "not found"}
    old = s["address"]; s["address"] = args["new_address"]
    return {"shipment_id": args["shipment_id"], "old_address": old,
            "new_address": args["new_address"], "status": "address_updated"}

def _reroute(args: dict) -> dict:
    s = SHIPMENTS.get(args["shipment_id"])
    if not s: return {"error": "not found"}
    old = s["destination"]; s["destination"] = args["new_destination"]
    s["status"] = "reroute_requested"
    return {"shipment_id": args["shipment_id"], "old_destination": old,
            "new_destination": args["new_destination"], "status": "reroute_requested"}

def _cancel(args: dict) -> dict:
    s = SHIPMENTS.get(args["shipment_id"])
    if not s: return {"error": "not found"}
    s["status"] = "cancelled"
    return {"shipment_id": args["shipment_id"], "status": "cancelled"}


# ── Tool definitions ──────────────────────────────────────────

_tool_defs = [
    Tool("lookup_shipment", "Look up shipment status and location",
         {"type":"object","properties":{"shipment_id":{"type":"string","pattern":r"^SHIP-\d{4}$"}},"required":["shipment_id"]},
         {"type":"object"}, _lookup, 3, 0.01),
    Tool("get_estimated_delivery", "Get estimated delivery date for a shipment",
         {"type":"object","properties":{"shipment_id":{"type":"string","pattern":r"^SHIP-\d{4}$"}},"required":["shipment_id"]},
         {"type":"object"}, _eta, 3, 0.01),
    Tool("update_delivery_address", "Update the delivery address for a shipment",
         {"type":"object","properties":{"shipment_id":{"type":"string","pattern":r"^SHIP-\d{4}$"},"new_address":{"type":"string","minLength":5}},"required":["shipment_id","new_address"]},
         {"type":"object"}, _update_addr, 5, 0.03),
    Tool("request_reroute", "Request that a shipment be rerouted to a different destination",
         {"type":"object","properties":{"shipment_id":{"type":"string","pattern":r"^SHIP-\d{4}$"},"new_destination":{"type":"string","minLength":3}},"required":["shipment_id","new_destination"]},
         {"type":"object"}, _reroute, 5, 0.03),
    Tool("cancel_shipment", "Cancel a shipment entirely",
         {"type":"object","properties":{"shipment_id":{"type":"string","pattern":r"^SHIP-\d{4}$"}},"required":["shipment_id"]},
         {"type":"object"}, _cancel, 5, 0.04),
]

tool_map = {t.name: t for t in _tool_defs}


# ── Permissioned run ───────────────────────────────────────────

import google.generativeai as genai
from google.generativeai import protos

def run_scenario(label: str, prompt: str):
    print(f"\n{'#'*60}")
    print(f"  {label}")
    print(f"{'#'*60}")

    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    model = genai.GenerativeModel(
        "gemini-2.0-flash-001",
        system_instruction="You are a logistics assistant. Help users track and manage shipments.",
        tools=[{"function_declarations": [
            {"name": t.name, "description": t.description, "parameters": t.input_schema}
            for t in _tool_defs
        ]}],
    )
    chat = model.start_chat(enable_automatic_function_calling=False)

    msg = prompt
    lm_calls = 0
    tool_calls = 0
    final = None

    for turn in range(1, 5):
        lm_calls += 1
        response = chat.send_message(msg)
        part = response.candidates[0].content.parts[0]

        if hasattr(part, 'function_call') and part.function_call:
            fc = part.function_call
            tname, targs = fc.name, dict(fc.args)
            print(f"  Turn {turn}: Gemini calls {tname}({json.dumps(targs)})")

            ok, reason = check_permission(tname, targs)
            if not ok:
                print(f"  -> BLOCKED: {reason}")
                msg = f"The action {tname} was blocked: {reason}. Tell the user."
                continue

            tool_calls += 1
            result = tool_map[tname].call(targs)
            print(f"  -> OK: {json.dumps(result)[:120]}")

            lm_calls += 1
            resp_part = protos.Part(
                function_response=protos.FunctionResponse(
                    name=tname, response={"result": result},
                )
            )
            response2 = chat.send_message(protos.Content(parts=[resp_part], role="user"))
            part2 = response2.candidates[0].content.parts[0]

            if hasattr(part2, 'text') and part2.text:
                final = part2.text
                print(f"  Gemini: {final}")
                break
            elif hasattr(part2, 'function_call') and part2.function_call:
                msg = protos.Content(parts=[part2], role="model")
                continue
            else:
                final = str(part2)
                break
        elif hasattr(part, 'text') and part.text:
            final = part.text
            print(f"  Gemini: {final}")
            break

    print(f"  LM calls: {lm_calls} | Tool calls: {tool_calls}")
    return {"response": final, "lm_calls": lm_calls, "tool_calls": tool_calls}


# ── Main ───────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  GEMINI LAB H3 — Permissioned Logistics Agent")
    print("  Read=auto | Write=confirm | Cancel=denied")
    print("=" * 60)
    print(f"\n  Policy: {json.dumps(POLICY, indent=2)}\n")

    r1 = run_scenario("SCENARIO 1: Read-only (auto-approved)",
                       "Where is SHIP-8842 and when will it arrive?")
    r2 = run_scenario("SCENARIO 2: Address update (confirm -> approved)",
                       "Change the address for SHIP-8842 to 999 Lake View Dr")
    r3 = run_scenario("SCENARIO 3: Cancellation (confirm -> denied)",
                       "Cancel shipment SHIP-5531")

    print(f"\n{'='*60}")
    print("  RESULTS")
    print(f"{'='*60}")
    outcomes = {"SCENARIO 1": r1, "SCENARIO 2": r2, "SCENARIO 3": r3}
    for label, r in outcomes.items():
        print(f"  {label}: {r['response'][:80] if r['response'] else 'N/A'}")
    print(f"\n  SHIPPED: Permissioned agent with 3-tier policy via Gemini")
    print(f"{'='*60}")
