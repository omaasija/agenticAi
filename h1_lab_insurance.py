"""
LAB H1 — INSURANCE: Claims-triage agent with query() + two in-process MCP tools.

SHIPS: A working SDK agent + JSON triage output.
Run: python h1_lab_insurance.py
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))

from agent_framework import Tool
from lab_framework import query


CLAIMS_DB = {
    "CLM-3321": {
        "type": "auto",
        "damage": "rear-end collision, bumper and trunk damage",
        "estimated_repair": 4200,
        "policy_limit": 50000,
        "deductible": 500,
        "at_fault": "driver",
        "injuries": False,
    },
    "CLM-1107": {
        "type": "homeowners",
        "damage": "water damage from burst pipe, basement flooded",
        "estimated_repair": 18500,
        "policy_limit": 100000,
        "deductible": 2500,
        "at_fault": "none",
        "injuries": False,
    },
    "CLM-9876": {
        "type": "liability",
        "damage": "third-party bodily injury claim, medical bills $12k",
        "estimated_repair": 12000,
        "policy_limit": 300000,
        "deductible": 0,
        "at_fault": "driver",
        "injuries": True,
    },
}


def _assess_claim(args: dict) -> dict:
    cid = args["claim_id"]
    claim = CLAIMS_DB.get(cid)
    if not claim:
        return {"error": f"claim {cid} not found"}
    severity = "low"
    if claim["estimated_repair"] > 10000:
        severity = "high"
    elif claim["estimated_repair"] > 3000:
        severity = "medium"
    if claim["injuries"]:
        severity = "critical"
    rec = "fast-track" if severity in ("critical", "high") else "standard-review"
    return {
        "claim_id": cid,
        "type": claim["type"],
        "severity": severity,
        "recommended_action": rec,
        "estimated_payout": min(claim["estimated_repair"], claim["policy_limit"]),
        "deductible": claim["deductible"],
        "injuries_reported": claim["injuries"],
    }

tool_assess_claim = Tool(
    name="assess_claim",
    description="Assess an insurance claim and return a triage severity and recommended action",
    input_schema={
        "type": "object",
        "properties": {
            "claim_id": {"type": "string", "pattern": r"^CLM-\d{4}$"},
        },
        "required": ["claim_id"],
    },
    output_schema={
        "type": "object",
        "properties": {
            "claim_id": {"type": "string"},
            "severity": {"type": "string"},
            "recommended_action": {"type": "string"},
            "estimated_payout": {"type": "number"},
        },
    },
    fn=_assess_claim, timeout_s=5, cost_budget=0.02, is_idempotent=True,
)


def _check_policy_coverage(args: dict) -> dict:
    cid = args["claim_id"]
    claim = CLAIMS_DB.get(cid)
    if not claim:
        return {"error": f"claim {cid} not found"}
    remaining = claim["policy_limit"] - claim["estimated_repair"]
    return {
        "claim_id": cid,
        "policy_limit": claim["policy_limit"],
        "deductible": claim["deductible"],
        "estimated_repair": claim["estimated_repair"],
        "coverage_remaining": max(0, remaining),
        "coverage_sufficient": remaining >= 0,
    }

tool_check_policy = Tool(
    name="check_policy_coverage",
    description="Check how much coverage remains on a claim's policy after estimated repairs",
    input_schema={
        "type": "object",
        "properties": {
            "claim_id": {"type": "string", "pattern": r"^CLM-\d{4}$"},
        },
        "required": ["claim_id"],
    },
    output_schema={
        "type": "object",
        "properties": {
            "policy_limit": {"type": "number"},
            "coverage_remaining": {"type": "number"},
            "coverage_sufficient": {"type": "boolean"},
        },
    },
    fn=_check_policy_coverage, timeout_s=5, cost_budget=0.02, is_idempotent=True,
)


if __name__ == "__main__":
    BAR = "=" * 60
    print(BAR)
    print("  LAB H1 - INSURANCE: Claims Triage Agent")
    print("  Uses query() + two in-process MCP tools")
    print(BAR)

    for cid in ["CLM-3321", "CLM-1107", "CLM-9876"]:
        prompt = f"Triage claim {cid}: assess severity and check coverage. Return JSON."
        result = query(
            tools=[tool_assess_claim, tool_check_policy],
            prompt=prompt,
            system="You are a claims triage specialist. Always call BOTH assess_claim "
                   "and check_policy_coverage, then combine the results into a JSON decision.",
            max_turns=6,
        )

        print(f"\n{'-'*60}")
        print(f"  Claim: {cid}")
        print(f"{'-'*60}")
        print(f"  Response: {result['response']}")
        if result['structured']:
            print(f"  Structured: {json.dumps(result['structured'], indent=2)}")
        else:
            print(f"  Structured: N/A")
        print(f"  Metrics: {json.dumps(result['metrics'], indent=2)}")
        for t in result["turns"]:
            print(f"    Turn {t['index']}: {t['thought'][:80]}")
            for tn, args in t.get("tool_calls", []):
                print(f"      -> {tn}({json.dumps(args)})")

    print(f"\n{BAR}")
    print("  SHIPPED: query()-based agent with structured JSON triage output")
    print("  Tools: assess_claim, check_policy_coverage (MCP-style)")
    print("  Each claim produces: severity, recommended_action, estimated_payout, coverage")
    print(BAR)
