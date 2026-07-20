"""
H2 — INSURANCE: Two typed tools (policy-lookup, claims-status) with
JSON-Schema + validation. Run with:  python h2_insurance.py
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))

from agent_framework import Tool, Agent, print_run_summary

# ── Fake data store ─────────────────────────────────────────────

POLICIES = {
    "POL-8842": {
        "coverage": "comprehensive",
        "limit": 500_000,
        "deductible": 2_500,
        "expiry": "2027-06-30",
        "holder": "Alice Johnson",
    },
    "POL-1133": {
        "coverage": "liability_only",
        "limit": 100_000,
        "deductible": 1_000,
        "expiry": "2026-12-15",
        "holder": "Bob Chen",
    },
}

CLAIMS = {
    "CLM-3321": {
        "status": "approved",
        "amount_paid": 320_000,
        "remaining": 180_000,
        "last_action": "2026-07-10 — claim approved, payout sent",
        "policy_id": "POL-8842",
    },
    "CLM-1107": {
        "status": "in_review",
        "amount_paid": 0,
        "remaining": 0,
        "last_action": "2026-07-14 — documents requested from adjuster",
        "policy_id": "POL-1133",
    },
    "CLM-9876": {
        "status": "denied",
        "amount_paid": 0,
        "remaining": 0,
        "last_action": "2026-07-12 — denied: exclusion clause E-7 applies",
        "policy_id": "POL-8842",
    },
}

# ── Tool: policy-lookup ─────────────────────────────────────────

def _policy_lookup(args: dict) -> dict:
    pid = args["policy_id"]
    pol = POLICIES.get(pid)
    if not pol:
        return {"error": f"policy {pid} not found"}
    return dict(pol)

tool_policy_lookup = Tool(
    name="policy_lookup",
    description="Look up an insurance policy by its policy ID (e.g. POL-8842)",
    input_schema={
        "type": "object",
        "properties": {
            "policy_id": {
                "type": "string",
                "pattern": r"^POL-\d{4}$",
                "description": "Policy ID in format POL-XXXX",
            },
        },
        "required": ["policy_id"],
    },
    output_schema={
        "type": "object",
        "properties": {
            "coverage": {"type": "string"},
            "limit": {"type": "number"},
            "deductible": {"type": "number"},
            "expiry": {"type": "string"},
        },
    },
    fn=_policy_lookup,
    timeout_s=5,
    cost_budget=0.01,
    is_idempotent=True,
)

# ── Tool: claims-status ─────────────────────────────────────────

def _claims_status(args: dict) -> dict:
    cid = args["claim_id"]
    cl = CLAIMS.get(cid)
    if not cl:
        return {"error": f"claim {cid} not found"}
    return dict(cl)

tool_claims_status = Tool(
    name="claims_status",
    description="Check the status and details of a claim by its claim ID (e.g. CLM-3321)",
    input_schema={
        "type": "object",
        "properties": {
            "claim_id": {
                "type": "string",
                "pattern": r"^CLM-\d{4}$",
                "description": "Claim ID in format CLM-XXXX",
                "maxLength": 20,
            },
        },
        "required": ["claim_id"],
    },
    output_schema={
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["approved", "in_review", "denied", "pending"],
            },
            "amount_paid": {"type": "number"},
            "remaining": {"type": "number"},
            "last_action": {"type": "string"},
        },
    },
    fn=_claims_status,
    timeout_s=10,
    cost_budget=0.05,
    is_idempotent=False,  # status may change
)


# ── Run ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    agent = Agent(
        tools=[tool_policy_lookup, tool_claims_status],
        system="You are an insurance claims assistant. You help adjusters "
               "look up policy details and claim statuses.",
        max_turns=4,
        verbose=True,
    )

    # ── Query that triggers both tools ──
    print("=" * 60)
    print("SCENARIO A: Claims adjuster asks about policy + claim")
    print("=" * 60)
    run1 = agent.run("What's the policy limit and claim status for CLM-3321?")

    # The SimulatedLLM should pick claims_status (score: CLM-3321 matches claim_id pattern,
    # "claim" in description). But it might miss the policy part — this demonstrates
    # that the agent may need multiple turns.

    print_run_summary(run1)

    # ── Query with malformed ID (validation test) ──
    print("\n" + "=" * 60)
    print("SCENARIO B: Malformed claim ID — validation should catch it")
    print("=" * 60)
    run2 = agent.run("Check claim XYZ-123")
    print_run_summary(run2)

    # ── Show both tools' schemas ──
    print("\n" + "=" * 60)
    print("TOOL SCHEMAS")
    print("=" * 60)
    for t in [tool_policy_lookup, tool_claims_status]:
        print(f"\n  {t.name}")
        print(f"    Description: {t.description}")
        print(f"    Input schema:  {json.dumps(t.input_schema, indent=4)}")
        print(f"    Output schema: {json.dumps(t.output_schema, indent=4)}")
        print(f"    Timeout: {t.timeout_s}s | Cost budget: ${t.cost_budget:.2f} | Idempotent: {t.is_idempotent}")
        print()


