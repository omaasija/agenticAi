"""
H3 — TRANSPORTATION: A2A handoff with Agent Cards.

A planner agent plans a shipment route, then hands off to a
customer-comms agent via A2A protocol — both discovered through
Agent Cards.

SHIPS AS: Two collaborating agents with Agent Card discovery + handoff.
"""

import json
import time
from dataclasses import dataclass, field
from typing import Any

import google.generativeai as genai


# ═══════════════════════════════════════════════════════════════════════
# Agent Card — A2A discovery metadata
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class AgentCard:
    agent_id: str
    name: str
    description: str
    capabilities: list[str]
    skills: list[str]
    auth_required: bool = False
    endpoint: str = "in-process"

    def to_json(self) -> str:
        return json.dumps({
            "agent_id": self.agent_id,
            "name": self.name,
            "description": self.description,
            "capabilities": self.capabilities,
            "skills": self.skills,
            "auth_required": self.auth_required,
            "endpoint": self.endpoint,
        }, indent=2)


# ── Registry — local agent discovery ──────────────────────────────────

class AgentRegistry:
    """In-process A2A registry. Agents publish cards; agents discover each other."""

    def __init__(self):
        self._agents: dict[str, AgentCard] = {}

    def register(self, card: AgentCard):
        self._agents[card.agent_id] = card
        print(f"[REGISTRY] Registered: {card.name} ({card.agent_id})")

    def discover(self, capability: str) -> list[AgentCard]:
        results = [
            a for a in self._agents.values()
            if capability in a.capabilities
        ]
        return results

    def get(self, agent_id: str) -> AgentCard | None:
        return self._agents.get(agent_id)


# ═══════════════════════════════════════════════════════════════════════
# A2A Message — handoff envelope
# ═══════════════════════════════════════════════════════════════════════

@dataclass
class A2AMessage:
    source_agent: str
    target_agent: str
    intent: str                    # e.g. "plan_route", "notify_customer"
    payload: dict[str, Any]
    thread_id: str = ""
    timestamp: float = 0.0

    def to_dict(self) -> dict:
        return {
            "source": self.source_agent,
            "target": self.target_agent,
            "intent": self.intent,
            "payload": self.payload,
            "thread_id": self.thread_id,
            "timestamp": self.timestamp or time.time(),
        }


# ═══════════════════════════════════════════════════════════════════════
# Agent Base — all agents run the same receive → process → handoff loop
# ═══════════════════════════════════════════════════════════════════════

class A2AAgent:
    def __init__(self, card: AgentCard, registry: AgentRegistry, llm):
        self.card = card
        self.registry = registry
        self.llm = llm

    def handle_message(self, msg: A2AMessage) -> A2AMessage | None:
        """Process an incoming A2A message. Return a response or handoff, or None."""
        raise NotImplementedError


# ═══════════════════════════════════════════════════════════════════════
# Planner Agent — plans route, hands off to customer-comms
# ═══════════════════════════════════════════════════════════════════════

class PlannerAgent(A2AAgent):
    def handle_message(self, msg: A2AMessage) -> A2AMessage | None:
        print(f"\n[PLANNER] Received: intent={msg.intent}, payload={msg.payload}")

        if msg.intent == "plan_shipment":
            origin = msg.payload.get("origin", "unknown")
            destination = msg.payload.get("destination", "unknown")
            package = msg.payload.get("package", "unknown")

            # Use Gemini to plan the route
            prompt = (
                f"Plan a shipping route for:\n"
                f"  Package: {package}\n"
                f"  From: {origin}\n"
                f"  To: {destination}\n"
                f"Provide: preferred carrier, estimated transit time, and cost estimate."
            )
            plan = self.llm.generate_content(prompt).text.strip()
            print(f"  [PLANNER] Route plan: {plan}")

            # Discover a customer-comms agent via Agent Card
            comms_agents = self.registry.discover("customer_communication")
            if not comms_agents:
                print("  [PLANNER] No customer-comms agent found!")
                return None

            target = comms_agents[0]
            print(f"  [PLANNER] Handing off to {target.name} ({target.agent_id})")

            # A2A handoff
            return A2AMessage(
                source_agent=self.card.agent_id,
                target_agent=target.agent_id,
                intent="notify_customer",
                payload={
                    "customer": msg.payload.get("customer", "Valued Customer"),
                    "package": package,
                    "origin": origin,
                    "destination": destination,
                    "plan": plan,
                    "shipment_id": msg.payload.get("shipment_id", ""),
                },
                thread_id=msg.thread_id,
            )

        return None


# ═══════════════════════════════════════════════════════════════════════
# Customer-Comms Agent — receives handoff, sends notification
# ═══════════════════════════════════════════════════════════════════════

class CustomerCommsAgent(A2AAgent):
    def handle_message(self, msg: A2AMessage) -> A2AMessage | None:
        print(f"\n[COMMS] Received handoff from {msg.source_agent}: intent={msg.intent}")

        if msg.intent == "notify_customer":
            customer = msg.payload.get("customer", "Customer")
            plan = msg.payload.get("plan", "")
            shipment_id = msg.payload.get("shipment_id", "")

            # Use Gemini to write a customer-friendly message
            prompt = (
                f"Write a friendly SMS notification for {customer} about their shipment "
                f"(ID: {shipment_id}). Include this plan: {plan}. "
                f"Keep it under 160 characters."
            )
            notification = self.llm.generate_content(prompt).text.strip()
            print(f"  [COMMS] Notification to {customer}:")
            print(f"  → {notification}")

            return A2AMessage(
                source_agent=self.card.agent_id,
                target_agent=msg.source_agent,
                intent="notification_sent",
                payload={"customer": customer, "message": notification},
                thread_id=msg.thread_id,
            )

        return None


# ═══════════════════════════════════════════════════════════════════════
# Run the A2A handoff
# ═══════════════════════════════════════════════════════════════════════

def run_a2a_handoff(registry: AgentRegistry, cards: list[AgentCard], agents: list[A2AAgent], initial_msg: A2AMessage):
    """Simple message loop: pass message to the right agent, follow handoffs."""
    current = initial_msg
    max_hops = 5
    hop = 0

    while current and hop < max_hops:
        hop += 1
        # Find the target agent
        target_agent = next((a for a in agents if a.card.agent_id == current.target_agent), None)
        if not target_agent:
            print(f"[A2A] No agent found for {current.target_agent}")
            break

        # Agent processes the message — may return a handoff
        response = target_agent.handle_message(current)
        current = response

    print("\n[A2A] Handoff chain complete.")


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    genai.configure(api_key="YOUR_GEMINI_API_KEY")
    llm = genai.GenerativeModel("gemini-2.0-flash-001")

    # ── Registry & Agent Cards ──
    registry = AgentRegistry()

    planner_card = AgentCard(
        agent_id="planner-001",
        name="Route Planner",
        description="Plans optimal shipping routes and selects carriers",
        capabilities=["route_planning", "carrier_selection"],
        skills=["logistics_optimization", "cost_estimation"],
    )

    comms_card = AgentCard(
        agent_id="comms-001",
        name="Customer Communications",
        description="Notifies customers about shipment status and changes",
        capabilities=["customer_communication", "notification"],
        skills=["sms", "email", "personalization"],
    )

    registry.register(planner_card)
    registry.register(comms_card)

    print("\n── Agent Cards Published ──")
    print(planner_card.to_json())
    print()
    print(comms_card.to_json())

    # ── Instantiate agents ──
    planner = PlannerAgent(planner_card, registry, llm)
    comms = CustomerCommsAgent(comms_card, registry, llm)

    # ── Kick off A2A handoff ──
    initial = A2AMessage(
        source_agent="user",
        target_agent="planner-001",
        intent="plan_shipment",
        payload={
            "customer": "Alice Johnson",
            "package": "Electronics — 15kg crate",
            "origin": "Dallas, TX",
            "destination": "Atlanta, GA",
            "shipment_id": "SHP-2026-7713",
        },
        thread_id="thread-alpha",
    )

    print("\n═══════════════════════════════════════")
    print("  A2A Handoff: Planner → Customer-Comms")
    print("═══════════════════════════════════════")

    run_a2a_handoff(registry, [planner_card, comms_card], [planner, comms], initial)
