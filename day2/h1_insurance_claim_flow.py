"""
H1 — INSURANCE & HEALTHCARE: Multi-agent claim flow.
Supervisor routes claims through intake → adjudication → comms sub-agents.
Built on LangGraph with Gemini for all agent decisions.
"""

import json
from dataclasses import dataclass, field
from typing import Literal

from langgraph.graph import StateGraph, END

import google.generativeai as genai


# ── State ─────────────────────────────────────────────────────────────

@dataclass
class ClaimState:
    claim_id: str = ""
    patient_name: str = ""
    diagnosis: str = ""
    treatment: str = ""
    claim_amount: float = 0.0
    policy_number: str = ""
    documents: list[str] = field(default_factory=list)
    validated: bool = False
    coverage_eligible: bool = False
    approved_amount: float = 0.0
    denial_reason: str = ""
    communication_log: list[str] = field(default_factory=list)
    status: str = "new"          # new → intake_done → adjudicated → comms_done → closed / denied


# ── Simulated data store ──────────────────────────────────────────────

POLICIES = {
    "POL-1001": {"holder": "Jane Doe", "coverage": 0.80, "max": 100_000},
    "POL-1002": {"holder": "John Smith", "coverage": 0.70, "max": 50_000},
}


# ── Gemini helpers ────────────────────────────────────────────────────

def gemini_decision(prompt: str) -> str:
    model = genai.GenerativeModel("gemini-2.0-flash-001")
    return model.generate_content(prompt).text.strip()


# ── Supervisor ────────────────────────────────────────────────────────

def supervisor_router(state: ClaimState) -> Literal["intake", "adjudicate", "comms", "__end__"]:
    if state.status == "new":
        return "intake"
    elif state.status == "intake_done":
        return "adjudicate"
    elif state.status in ("adjudicated", "denied"):
        return "comms"
    else:
        return "__end__"


# ── Intake sub-agent ──────────────────────────────────────────────────

def intake_agent(state: ClaimState) -> dict:
    print(f"[INTAKE] Processing claim {state.claim_id} for {state.patient_name}")

    # Validate policy exists
    policy = POLICIES.get(state.policy_number)
    if not policy:
        return {"status": "intake_done", "validated": False, "denial_reason": "Invalid policy number"}

    # Use Gemini to extract structured info from unstructured claim text
    prompt = (
        f"Extract diagnosis and treatment from this claim:\n"
        f"Diagnosis: {state.diagnosis}\nTreatment: {state.treatment}\n"
        f"Return as JSON: {{\"diagnosis\": \"...\", \"treatment\": \"...\"}}"
    )
    result = gemini_decision(prompt)

    print(f"  → Gemini extracted: {result}")
    return {"validated": True, "status": "intake_done"}


# ── Adjudication sub-agent ────────────────────────────────────────────

def adjudicate_agent(state: ClaimState) -> dict:
    print(f"[ADJUDICATE] Evaluating claim {state.claim_id}")

    policy = POLICIES.get(state.policy_number)

    # Gemini evaluates medical necessity
    prompt = (
        f"Evaluate this insurance claim for medical necessity:\n"
        f"Diagnosis: {state.diagnosis}\nTreatment: {state.treatment}\n"
        f"Claim amount: ${state.claim_amount}\n"
        f"Policy max: ${policy['max']}\n"
        f"Should this be approved? Reply with just YES or NO followed by a short reason."
    )
    decision = gemini_decision(prompt)
    print(f"  → Gemini adjudication: {decision}")

    if "YES" in decision.upper() and state.claim_amount <= policy["max"]:
        approved = round(state.claim_amount * policy["coverage"], 2)
        return {
            "coverage_eligible": True,
            "approved_amount": approved,
            "status": "adjudicated",
        }
    else:
        return {
            "coverage_eligible": False,
            "approved_amount": 0,
            "denial_reason": decision,
            "status": "denied",
        }


# ── Comms sub-agent ───────────────────────────────────────────────────

def comms_agent(state: ClaimState) -> dict:
    print(f"[COMMS] Notifying {state.patient_name} about claim {state.claim_id}")

    if state.coverage_eligible:
        message = (
            f"Dear {state.patient_name}, your claim {state.claim_id} is approved. "
            f"Covered amount: ${state.approved_amount}. You will receive payment within 5 business days."
        )
        final_status = "closed"
    else:
        message = (
            f"Dear {state.patient_name}, your claim {state.claim_id} could not be approved. "
            f"Reason: {state.denial_reason}. Please contact support for further assistance."
        )
        final_status = "denied"

    print(f"  → {message}")
    return {
        "communication_log": state.communication_log + [message],
        "status": "comms_done",
    }


# ── Build graph ───────────────────────────────────────────────────────

builder = StateGraph(ClaimState)

builder.add_node("intake", intake_agent)
builder.add_node("adjudicate", adjudicate_agent)
builder.add_node("comms", comms_agent)

builder.set_conditional_entry_point(supervisor_router)

builder.add_conditional_edges("intake", supervisor_router)
builder.add_conditional_edges("adjudicate", supervisor_router)
builder.add_conditional_edges("comms", supervisor_router)

graph = builder.compile()


# ── Run ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    genai.configure(api_key="YOUR_GEMINI_API_KEY")

    claim = ClaimState(
        claim_id="CLM-2026-0842",
        patient_name="Jane Doe",
        diagnosis="Acute lower back pain with radiculopathy",
        treatment="MRI lumbar spine, physical therapy 12 sessions, NSAIDs",
        claim_amount=8_450.00,
        policy_number="POL-1001",
    )

    final = graph.invoke(claim)

    print("\n═══════════════════════════════════════")
    print(f"Claim:      {final.claim_id}")
    print(f"Patient:    {final.patient_name}")
    print(f"Status:     {final.status}")
    print(f"Approved:   ${final.approved_amount}")
    print(f"Messages:   {final.communication_log[-1] if final.communication_log else 'none'}")
    if final.denial_reason:
        print(f"Denial:     {final.denial_reason}")
    print("═══════════════════════════════════════")
