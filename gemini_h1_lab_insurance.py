"""
Gemini LAB H1 — INSURANCE: Claims-triage agent with query() + JSON output.

Gemini assesses claims and checks coverage, returns structured triage decisions.
Run: set GEMINI_API_KEY=your_key && python gemini_h1_lab_insurance.py
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))

if not os.environ.get("GEMINI_API_KEY"):
    print("ERROR: Set GEMINI_API_KEY environment variable first.")
    sys.exit(1)

from gemini_framework import Tool, query

# ── Data ───────────────────────────────────────────────────────

CLAIMS = {
    "CLM-3321": {"type": "auto",
                  "damage": "rear-end collision, bumper and trunk damage",
                  "estimated_repair": 4200, "policy_limit": 50000,
                  "deductible": 500, "at_fault": "driver", "injuries": False},
    "CLM-1107": {"type": "homeowners",
                  "damage": "water damage from burst pipe, basement flooded",
                  "estimated_repair": 18500, "policy_limit": 100000,
                  "deductible": 2500, "at_fault": "none", "injuries": False},
    "CLM-9876": {"type": "liability",
                  "damage": "third-party bodily injury, medical bills $12k",
                  "estimated_repair": 12000, "policy_limit": 300000,
                  "deductible": 0, "at_fault": "driver", "injuries": True},
}

def _assess_claim(args: dict) -> dict:
    c = CLAIMS.get(args["claim_id"])
    if not c:
        return {"error": f"claim {args['claim_id']} not found"}
    sev = "low"
    if c["estimated_repair"] > 10000: sev = "high"
    elif c["estimated_repair"] > 3000: sev = "medium"
    if c["injuries"]: sev = "critical"
    return {"claim_id": args["claim_id"], "type": c["type"], "severity": sev,
            "recommended_action": "fast-track" if sev in ("critical","high") else "standard-review",
            "estimated_payout": min(c["estimated_repair"], c["policy_limit"]),
            "deductible": c["deductible"], "injuries_reported": c["injuries"]}

def _check_coverage(args: dict) -> dict:
    c = CLAIMS.get(args["claim_id"])
    if not c:
        return {"error": f"claim {args['claim_id']} not found"}
    rem = c["policy_limit"] - c["estimated_repair"]
    return {"claim_id": args["claim_id"], "policy_limit": c["policy_limit"],
            "deductible": c["deductible"], "estimated_repair": c["estimated_repair"],
            "coverage_remaining": max(0, rem), "coverage_sufficient": rem >= 0}

tool_assess = Tool(
    name="assess_claim",
    description="Assess an insurance claim and return triage severity and recommended action",
    input_schema={"type": "object", "properties": {
        "claim_id": {"type": "string", "pattern": r"^CLM-\d{4}$",
                     "description": "Claim ID in format CLM-XXXX"},
    }, "required": ["claim_id"]},
    output_schema={"type": "object"},
    fn=_assess_claim, timeout_s=5, cost_budget=0.02,
)

tool_coverage = Tool(
    name="check_policy_coverage",
    description="Check how much coverage remains on a claim's policy",
    input_schema={"type": "object", "properties": {
        "claim_id": {"type": "string", "pattern": r"^CLM-\d{4}$"},
    }, "required": ["claim_id"]},
    output_schema={"type": "object"},
    fn=_check_coverage, timeout_s=5, cost_budget=0.02,
)


# ── Run ────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  GEMINI LAB H1 — Claims Triage Agent")
    print("  query() + two MCP-style tools -> structured JSON output")
    print("=" * 60)

    for cid in ["CLM-3321", "CLM-1107", "CLM-9876"]:
        r = query(
            tools=[tool_assess, tool_coverage],
            prompt=f"Triage claim {cid}: assess severity and check coverage.",
            system="You are a claims triage specialist. Call BOTH assess_claim "
                   "and check_policy_coverage, then summarise the results.",
            max_turns=6,
        )
        print(f"\n  Claim: {cid}")
        print(f"  Response: {r['response']}")
        print(f"  LM calls: {r['lm_calls']} | Tool calls: {r['tool_calls_count']} | "
              f"Duration: {r['duration_ms']}ms")
        for t in r["turns"]:
            for tn, args in t.get("tool_calls", []):
                print(f"    -> {tn}({json.dumps(args)})")

    print(f"\n{'='*60}")
    print("  SHIPPED: Claims triage with real Gemini function calling")
    print("=" * 60)
