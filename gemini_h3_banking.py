"""
Gemini H3 — BANKING: Agent vs hardcoded pipeline on the same task.

Agent uses real Gemini. Pipeline is a deterministic script.
Compares: steps, LM calls, tool calls, duration, edge case handling.
Run: set GEMINI_API_KEY=your_key && python gemini_h3_banking.py
"""

import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))

if not os.environ.get("GEMINI_API_KEY"):
    print("ERROR: Set GEMINI_API_KEY environment variable first.")
    sys.exit(1)

from gemini_framework import Tool, GeminiAgent

# ── Banking backend ────────────────────────────────────────────

class Bank:
    def __init__(self):
        self.accounts = {"checking": 0.0, "savings": 1200.0}
        self.txn_log = []

bank = Bank()

def _get_balance(args: dict) -> dict:
    acct = args["account"]
    bal = bank.accounts.get(acct)
    if bal is None:
        return {"error": f"unknown account '{acct}'"}
    return {"account": acct, "balance": bal}

def _transfer(args: dict) -> dict:
    from_a, to_a, amt = args["from_account"], args["to_account"], args["amount"]
    for a in (from_a, to_a):
        if a not in bank.accounts:
            return {"error": f"unknown account '{a}'"}
    if amt <= 0:
        return {"error": "amount must be positive"}
    if bank.accounts[from_a] < amt:
        return {"success": False, "error": f"insufficient funds in {from_a}: ${bank.accounts[from_a]:.2f}"}
    bank.accounts[from_a] -= amt
    bank.accounts[to_a] += amt
    bank.txn_log.append({"from": from_a, "to": to_a, "amount": amt})
    return {"success": True, "new_balance_from": bank.accounts[from_a]}

def _notify(args: dict) -> dict:
    return {"notification_sent": True, "account": args["account"],
            "message": args["message"]}


# ── Tools ──────────────────────────────────────────────────────

tool_balance = Tool(
    name="get_balance",
    description="Get the current balance for a bank account (checking or savings)",
    input_schema={"type": "object", "properties": {
        "account": {"type": "string", "enum": ["checking", "savings"]},
    }, "required": ["account"]},
    output_schema={"type": "object"},
    fn=_get_balance, timeout_s=3, cost_budget=0.01,
)

tool_transfer = Tool(
    name="transfer",
    description="Transfer money from one account to another",
    input_schema={"type": "object", "properties": {
        "from_account": {"type": "string", "enum": ["checking", "savings"]},
        "to_account": {"type": "string", "enum": ["checking", "savings"]},
        "amount": {"type": "number", "minimum": 0.01, "maximum": 100000},
    }, "required": ["from_account", "to_account", "amount"]},
    output_schema={"type": "object"},
    fn=_transfer, timeout_s=10, cost_budget=0.05,
)

tool_notify = Tool(
    name="send_notification",
    description="Send a notification or alert to the user",
    input_schema={"type": "object", "properties": {
        "account": {"type": "string"},
        "message": {"type": "string", "maxLength": 500},
    }, "required": ["account", "message"]},
    output_schema={"type": "object"},
    fn=_notify, timeout_s=3, cost_budget=0.01,
)


# ── Run agent ─────────────────────────────────────────────────

def run_agent(query_text: str) -> dict:
    agent = GeminiAgent(
        tools=[tool_balance, tool_transfer, tool_notify],
        system="You are a banking assistant. Handle transfers and balance alerts.",
        max_turns=6, verbose=False,
    )
    r = agent.run(query_text)
    return {
        "response": r["response"],
        "lm_calls": r["lm_calls"],
        "tool_calls": r["tool_calls_count"],
        "duration_ms": r["duration_ms"],
        "turns": len(r["turns"]),
    }


# ── Run pipeline ───────────────────────────────────────────────

def run_pipeline() -> dict:
    start = time.time()
    bal = _get_balance({"account": "checking"})
    tc, cost = 1, 0.01
    balance = bal.get("balance", 0)

    if balance < 500:
        return {"response": f"Insufficient funds: ${balance:.2f}",
                "lm_calls": 0, "tool_calls": tc, "duration_ms": 0,
                "turns": 0}

    tfer = _transfer({"from_account": "checking", "to_account": "savings", "amount": 500})
    tc += 1; cost += 0.05

    bal2 = _get_balance({"account": "checking"})
    tc += 1; cost += 0.01
    nb = bal2.get("balance", 0)

    if nb < 100:
        _notify({"account": "checking",
                 "message": f"Alert: balance ${nb:.2f} below $100"})
        tc += 1; cost += 0.01

    return {"response": f"Transfer done. Checking: ${nb:.2f}",
            "lm_calls": 0, "tool_calls": tc, "duration_ms": round((time.time()-start)*1000, 1),
            "turns": 1}


# ── Compare ────────────────────────────────────────────────────

def compare(label: str, agent_m: dict, pipe_m: dict):
    print(f"\n  {label}")
    print(f"  {'─'*45}")
    print(f"  {'Metric':<22} {'Agent':>10} {'Pipeline':>10}")
    rows = [("LM calls","lm_calls"), ("Tool calls","tool_calls"),
            ("Duration ms","duration_ms"), ("Response","response")]
    for lbl, k in rows:
        a = str(agent_m.get(k, "?"))[:30]
        p = str(pipe_m.get(k, "?"))[:30]
        print(f"  {lbl:<22} {a:>10} {p:>10}")
    print()


# ── Main ───────────────────────────────────────────────────────

if __name__ == "__main__":
    prompt = "Transfer $500 from checking to savings and notify me if the balance drops below $100"

    # Scenario 1: Sufficient
    bank.__init__(); bank.accounts["checking"] = 800.00
    print("="*60)
    print("  SCENARIO 1: Sufficient balance ($800)")
    print("="*60)
    a1 = run_agent(prompt); p1 = run_pipeline()
    compare("Sufficient Balance ($800)", a1, p1)

    # Scenario 2: Insufficient
    bank.__init__(); bank.accounts["checking"] = 340.00
    print("="*60)
    print("  SCENARIO 2: Insufficient funds ($340)")
    print("="*60)
    a2 = run_agent(prompt); p2 = run_pipeline()
    compare("Insufficient Funds ($340)", a2, p2)

    # Scenario 3: Boundary
    bank.__init__(); bank.accounts["checking"] = 550.00
    print("="*60)
    print("  SCENARIO 3: Boundary ($550 -> $50, notification fires)")
    print("="*60)
    a3 = run_agent(prompt); p3 = run_pipeline()
    compare("Boundary - Notification Triggered", a3, p3)

    print("="*60)
    print("  VERDICT")
    print("="*60)
    print("""
  Agent (Gemini):
    + Handles insufficient funds naturally via reasoning
    + Adapts to ambiguous instructions
    - Higher latency (real API calls), token cost

  Pipeline:
    + Zero LM cost, sub-second, fully deterministic
    - Brittle: every edge case needs explicit code

  Best: hybrid — agent plans WHAT, pipeline functions HOW.
""")
