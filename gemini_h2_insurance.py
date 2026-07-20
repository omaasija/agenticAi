"""
Gemini H2 — INSURANCE: Two typed tools with JSON-Schema + validation.

Uses real Gemini function calling. Tests both valid and malformed IDs.
Run: set GEMINI_API_KEY=your_key && python gemini_h2_insurance.py
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))

if not os.environ.get("GEMINI_API_KEY"):
    print("ERROR: Set GEMINI_API_KEY environment variable first.")
    sys.exit(1)

from gemini_framework import Tool, GeminiAgent

# ── Data ───────────────────────────────────────────────────────

POLICIES = {
    "POL-8842": {"coverage": "comprehensive", "limit": 500_000,
                  "deductible": 2_500, "expiry": "2027-06-30",
                  "holder": "Alice Johnson"},
    "POL-1133": {"coverage": "liability_only", "limit": 100_000,
                  "deductible": 1_000, "expiry": "2026-12-15",
                  "holder": "Bob Chen"},
}

CLAIMS = {
    "CLM-3321": {"status": "approved", "amount_paid": 320_000,
                  "remaining": 180_000,
                  "last_action": "Claim approved, payout sent",
                  "policy_id": "POL-8842"},
    "CLM-1107": {"status": "in_review", "amount_paid": 0, "remaining": 0,
                  "last_action": "Documents requested from adjuster",
                  "policy_id": "POL-1133"},
    "CLM-9876": {"status": "denied", "amount_paid": 0, "remaining": 0,
                  "last_action": "Denied: exclusion clause E-7 applies",
                  "policy_id": "POL-8842"},
}

def _policy_lookup(args: dict) -> dict:
    p = POLICIES.get(args["policy_id"])
    return dict(p) if p else {"error": f"policy {args['policy_id']} not found"}

def _claims_status(args: dict) -> dict:
    c = CLAIMS.get(args["claim_id"])
    return dict(c) if c else {"error": f"claim {args['claim_id']} not found"}


# ── Tool definitions ──────────────────────────────────────────

tool_policy = Tool(
    name="policy_lookup",
    description="Look up an insurance policy by its policy ID (e.g. POL-8842)",
    input_schema={"type": "object", "properties": {
        "policy_id": {"type": "string", "pattern": r"^POL-\d{4}$",
                      "description": "Policy ID in format POL-XXXX"},
    }, "required": ["policy_id"]},
    output_schema={"type": "object"},
    fn=_policy_lookup, timeout_s=5, cost_budget=0.01, is_idempotent=True,
)

tool_claims = Tool(
    name="claims_status",
    description="Check the status and details of a claim by its claim ID (e.g. CLM-3321)",
    input_schema={"type": "object", "properties": {
        "claim_id": {"type": "string", "pattern": r"^CLM-\d{4}$",
                     "description": "Claim ID in format CLM-XXXX",
                     "maxLength": 20},
    }, "required": ["claim_id"]},
    output_schema={"type": "object"},
    fn=_claims_status, timeout_s=10, cost_budget=0.05, is_idempotent=False,
)


# ── Run ────────────────────────────────────────────────────────

if __name__ == "__main__":
    agent = GeminiAgent(
        tools=[tool_policy, tool_claims],
        system="You are an insurance claims assistant helping adjusters "
               "look up policy details and claim statuses.",
        max_turns=6,
    )

    # Scenario A
    print("=" * 60)
    print("  SCENARIO A: Valid claim + policy query")
    print("=" * 60)
    r1 = agent.run("What's the policy limit and claim status for CLM-3321?")
    print(f"  Response: {r1['response']}")
    print(f"  LM calls: {r1['lm_calls']} | Tool calls: {r1['tool_calls_count']}")

    # Scenario B
    print(f"\n{'='*60}")
    print("  SCENARIO B: Malformed ID")
    print("=" * 60)
    r2 = agent.run("Check claim XYZ-123")
    print(f"  Response: {r2['response']}")
    print(f"  LM calls: {r2['lm_calls']} | Tool calls: {r2['tool_calls_count']}")

    # Print tool schemas
    print(f"\n{'='*60}")
    print("  TOOL SCHEMAS REGISTERED WITH GEMINI")
    print(f"{'='*60}")
    for t in [tool_policy, tool_claims]:
        print(f"\n  {t.name}")
        print(f"    Description: {t.description}")
        print(f"    Input schema: {json.dumps(t.input_schema, indent=4)}")
        print(f"    Timeout: {t.timeout_s}s | Cost: ${t.cost_budget:.2f}")
