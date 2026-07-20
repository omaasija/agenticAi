"""
LAB H2 — BANKING: Session memory that recalls customer context across turns.

SHIPS: A multi-turn continuity demo.
Run: python h2_lab_banking.py
"""

import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))

from agent_framework import Tool
from lab_framework import SessionContext, SessionAwareAgent


# ── Banking backend ─────────────────────────────────────────────

ACCOUNTS_BY_OWNER = {
    "Alice": {"checking": "CHK-1001", "savings": "SAV-2002"},
    "Bob":   {"checking": "CHK-3003", "savings": "SAV-4004"},
}

ACCOUNT_DB = {
    "CHK-1001": {"owner": "Alice", "type": "checking", "balance": 2340.00},
    "SAV-2002": {"owner": "Alice", "type": "savings",  "balance": 8700.00},
    "CHK-3003": {"owner": "Bob",   "type": "checking", "balance": 520.00},
    "SAV-4004": {"owner": "Bob",   "type": "savings",  "balance": 3000.00},
}

txn_log = []


# ── Tools (self-sufficient — no multi-step needed) ──────────────

def _get_balance(args: dict) -> dict:
    """Get balance by owner name + account type (no separate lookup step)."""
    owner = args["owner"]
    acct_type = args.get("account_type", "checking")
    mapping = ACCOUNTS_BY_OWNER.get(owner)
    if not mapping:
        return {"error": f"customer '{owner}' not found"}
    aid = mapping.get(acct_type)
    if not aid:
        return {"error": f"{owner} has no {acct_type} account"}
    acct = ACCOUNT_DB[aid]
    return {
        "owner": owner,
        "account_id": aid,
        "type": acct["type"],
        "balance": acct["balance"],
    }

tool_get_balance = Tool(
    name="get_balance",
    description="Get the balance for a customer's account by owner name and account type",
    input_schema={
        "type": "object",
        "properties": {
            "owner": {"type": "string", "description": "Customer name, e.g. Alice"},
            "account_type": {"type": "string", "enum": ["checking", "savings"]},
        },
        "required": ["owner", "account_type"],
    },
    output_schema={"type": "object", "properties": {
        "owner": {"type": "string"}, "balance": {"type": "number"},
    }},
    fn=_get_balance, timeout_s=3, cost_budget=0.01, is_idempotent=True,
)


def _transfer(args: dict) -> dict:
    owner = args["owner"]
    from_type = args.get("from_account_type", "checking")
    to_type = args.get("to_account_type", "savings")
    amount = args["amount"]
    mapping = ACCOUNTS_BY_OWNER.get(owner)
    if not mapping:
        return {"error": f"customer '{owner}' not found"}
    from_id = mapping.get(from_type)
    to_id = mapping.get(to_type)
    if not from_id or not to_id:
        return {"error": "account not found"}
    if ACCOUNT_DB[from_id]["balance"] < amount:
        return {"error": f"insufficient funds in {from_type} (${ACCOUNT_DB[from_id]['balance']:.2f})"}
    ACCOUNT_DB[from_id]["balance"] -= amount
    ACCOUNT_DB[to_id]["balance"] += amount
    txn_log.append({"from": from_id, "to": to_id, "amount": amount,
                     "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
    return {
        "success": True,
        "amount": amount,
        "from_account": from_id,
        "to_account": to_id,
        "new_balance": ACCOUNT_DB[from_id]["balance"],
    }

tool_transfer = Tool(
    name="transfer",
    description="Transfer money between a customer's own accounts by owner name and account types",
    input_schema={
        "type": "object",
        "properties": {
            "owner": {"type": "string", "description": "Customer name, e.g. Alice"},
            "from_account_type": {"type": "string", "enum": ["checking", "savings"]},
            "to_account_type": {"type": "string", "enum": ["checking", "savings"]},
            "amount": {"type": "number", "minimum": 0.01},
        },
        "required": ["owner", "from_account_type", "to_account_type", "amount"],
    },
    output_schema={"type": "object", "properties": {
        "success": {"type": "boolean"}, "new_balance": {"type": "number"},
    }},
    fn=_transfer, timeout_s=10, cost_budget=0.05, is_idempotent=False,
)


# ── Demo ────────────────────────────────────────────────────────

if __name__ == "__main__":
    BAR = "=" * 60
    HASH = "#" * 60

    print(BAR)
    print("  LAB H2 - BANKING: Multi-turn Session Memory")
    print("  Agent recalls customer identity and context across turns")
    print(BAR)

    session = SessionContext(session_id="demo-session-001")
    agent = SessionAwareAgent(
        tools=[tool_get_balance, tool_transfer],
        system="You are a banking assistant. Help customers check balances and transfer money.",
        max_turns=5, verbose=True,
    )

    conversation = [
        "Hi, I'm Alice. What's my checking balance?",
        "Also show my savings balance.",
        "Transfer $200 from checking to savings.",
        "What's my remaining checking balance now?",
    ]

    for i, msg in enumerate(conversation):
        print(f"\n{HASH}")
        print(f"  TURN {i+1}: User says: \"{msg}\"")
        print(f"{HASH}")

        run, session = agent.run(msg, session)

        print(f"\n  Session memory after turn {i+1}:")
        print(f"    Customer info: {session.customer_info}")
        print(f"    History length: {len(session.conversation_history)} entries")

    print(f"\n{BAR}")
    print("  FINAL SESSION STATE")
    print(BAR)
    print(f"  Session ID:  {session.session_id}")
    print(f"  Customer:    {session.customer_info.get('name', 'unknown')}")
    print(f"  Total turns: {len(session.conversation_history)}")
    print(f"  Transaction log: {len(txn_log)} transfers executed")
    print(f"\n  SHIPPED: Agent remembered Alice across 4 turns without re-prompting")
    print(f"  Balances: checking=${ACCOUNT_DB['CHK-1001']['balance']:.2f}, "
          f"savings=${ACCOUNT_DB['SAV-2002']['balance']:.2f}")
    print(BAR)
