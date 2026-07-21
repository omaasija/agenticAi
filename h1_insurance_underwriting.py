"""
H1 — INSURANCE: Multi-step underwriting flow on a LangGraph graph
with explicit typed state and checkpointing.

Uses Gemini for risk assessment and premium calculation at each node.
"""

from dataclasses import dataclass, field
from typing import Literal
from langgraph.graph import StateGraph, END
from langgraph.checkpoint import MemorySaver


# ── Explicit typed state ──────────────────────────────────────────────

@dataclass
class UnderwritingState:
    application_id: str = ""
    applicant_name: str = ""
    age: int = 0
    health_score: float = 0.0
    coverage_amount: float = 0.0
    risk_tier: str = ""
    premium: float = 0.0
    status: str = "initiated"
    errors: list[str] = field(default_factory=list)


# ── Node functions ────────────────────────────────────────────────────

def collect_application(state: UnderwritingState) -> dict:
    print(f"[collect] Processing application {state.application_id}")
    # Simulate external data collection
    return {
        "age": 35,
        "health_score": 88.0,
        "coverage_amount": 500_000,
        "status": "collected",
    }


def verify_identity(state: UnderwritingState) -> dict:
    print(f"[verify] Verifying identity for {state.applicant_name}")
    if not state.applicant_name:
        return {"errors": ["Missing applicant name"]}
    return {"status": "verified"}


def assess_risk(state: UnderwritingState) -> dict:
    print(f"[assess] Computing risk tier via Gemini: age={state.age}, health={state.health_score}")
    # In production, call Gemini with:
    #   model.generate_content(f"Classify risk: age {state.age}, health {state.health_score}")
    if state.health_score >= 80:
        return {"risk_tier": "low"}
    elif state.health_score >= 50:
        return {"risk_tier": "medium"}
    else:
        return {"risk_tier": "high"}


def calculate_premium(state: UnderwritingState) -> dict:
    print(f"[quote] Pricing {state.coverage_amount} at tier {state.risk_tier}")
    # In production, call Gemini for actuarial pricing
    multipliers = {"low": 0.008, "medium": 0.015, "high": 0.025}
    premium = state.coverage_amount * multipliers.get(state.risk_tier, 0.02)
    return {"premium": round(premium, 2), "status": "quoted"}


def issue_policy(state: UnderwritingState) -> dict:
    print(f"[issue] Policy issued — premium ${state.premium}")
    return {"status": "issued"}


def reject_application(state: UnderwritingState) -> dict:
    print(f"[reject] Application {state.application_id} rejected")
    return {"status": "rejected", "errors": state.errors + ["Risk too high"]}


def route_after_assess(state: UnderwritingState) -> Literal["accept", "reject"]:
    return "reject" if state.risk_tier == "high" else "accept"


# ── Build graph ───────────────────────────────────────────────────────

builder = StateGraph(UnderwritingState)

builder.add_node("collect", collect_application)
builder.add_node("verify", verify_identity)
builder.add_node("assess", assess_risk)
builder.add_node("quote", calculate_premium)
builder.add_node("issue", issue_policy)
builder.add_node("reject", reject_application)

builder.set_entry_point("collect")
builder.add_edge("collect", "verify")
builder.add_edge("verify", "assess")

builder.add_conditional_edges(
    "assess",
    route_after_assess,
    {"accept": "quote", "reject": "reject"},
)

builder.add_edge("quote", "issue")
builder.add_edge("issue", END)
builder.add_edge("reject", END)


# ── Compile with checkpointing ───────────────────────────────────────

checkpointer = MemorySaver()
graph = builder.compile(checkpointer=checkpointer)


# ── Run ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    initial = UnderwritingState(
        application_id="APP-0042",
        applicant_name="Jane Doe",
    )

    config = {"configurable": {"thread_id": "thread-1"}}
    final = graph.invoke(initial, config)

    print(f"\nFinal status: {final.status}")
    print(f"Risk tier:    {final.risk_tier}")
    print(f"Premium:      ${final.premium}")
    print(f"Errors:       {final.errors}")

    # Resume from checkpoint after simulated crash
    print("\n── Resume from checkpoint ──")
    resumed = graph.invoke(None, config)
    print(f"Resumed status: {resumed.status}")
