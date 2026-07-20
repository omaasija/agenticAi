"""
H3 - BANKING: ReAct agent vs hardcoded pipeline on the same task.

Task: "Transfer $500 from checking to savings and notify me if the
       balance drops below $100"

Measures: steps, tokens, cost, and how each handles edge cases.
Run with:  python h3_banking.py
"""

import sys, os, time, json
sys.path.insert(0, os.path.dirname(__file__))

from agent_framework import Tool, Agent, print_run_summary

BAR = "=" * 60


# -- Simulated banking backend -----------------------------------

class BankingBackend:
    def __init__(self):
        self.accounts = {"checking": 340.00, "savings": 1200.00}
        self.transaction_log = []

    def get_balance(self, account: str) -> float:
        if account not in self.accounts:
            raise ValueError(f"Unknown account '{account}'")
        return self.accounts[account]

    def transfer(self, from_acct: str, to_acct: str, amount: float) -> dict:
        for acct in (from_acct, to_acct):
            if acct not in self.accounts:
                raise ValueError(f"Unknown account '{acct}'")
        if amount <= 0:
            raise ValueError("Amount must be positive")
        if self.accounts[from_acct] < amount:
            return {
                "success": False,
                "error": f"Insufficient funds in {from_acct}: "
                         f"${self.accounts[from_acct]:.2f} < ${amount:.2f}",
            }
        self.accounts[from_acct] -= amount
        self.accounts[to_acct] += amount
        self.transaction_log.append({
            "from": from_acct, "to": to_acct,
            "amount": amount, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        })
        return {
            "success": True,
            "new_balance_from": self.accounts[from_acct],
            "new_balance_to": self.accounts[to_acct],
        }

    def send_notification(self, account: str, message: str) -> dict:
        return {"notification_sent": True, "account": account, "message": message}


backend = BankingBackend()


# -- Tool definitions --------------------------------------------

def _get_balance(args: dict) -> dict:
    try:
        bal = backend.get_balance(args["account"])
        return {"account": args["account"], "balance": bal}
    except ValueError as e:
        return {"error": str(e)}

def _transfer(args: dict) -> dict:
    return backend.transfer(args["from_account"], args["to_account"], args["amount"])

def _send_notification(args: dict) -> dict:
    return backend.send_notification(args["account"], args["message"])


tool_get_balance = Tool(
    name="get_balance",
    description="Get the current balance for a bank account",
    input_schema={
        "type": "object",
        "properties": {
            "account": {
                "type": "string", "enum": ["checking", "savings"],
            },
        },
        "required": ["account"],
    },
    output_schema={
        "type": "object",
        "properties": {"account": {"type": "string"}, "balance": {"type": "number"}},
    },
    fn=_get_balance, timeout_s=3, cost_budget=0.01, is_idempotent=True,
)

tool_transfer = Tool(
    name="transfer",
    description="Transfer money from one account to another",
    input_schema={
        "type": "object",
        "properties": {
            "from_account": {"type": "string", "enum": ["checking", "savings"]},
            "to_account":   {"type": "string", "enum": ["checking", "savings"]},
            "amount":       {"type": "number", "minimum": 0.01, "maximum": 100000},
        },
        "required": ["from_account", "to_account", "amount"],
    },
    output_schema={
        "type": "object",
        "properties": {"success": {"type": "boolean"}, "new_balance_from": {"type": "number"}},
    },
    fn=_transfer, timeout_s=10, cost_budget=0.05, is_idempotent=False,
)

tool_send_notification = Tool(
    name="send_notification",
    description="Send a notification or alert to the user",
    input_schema={
        "type": "object",
        "properties": {
            "account": {"type": "string"},
            "message": {"type": "string", "maxLength": 500},
        },
        "required": ["account", "message"],
    },
    output_schema={
        "type": "object",
        "properties": {"notification_sent": {"type": "boolean"}},
    },
    fn=_send_notification, timeout_s=3, cost_budget=0.01, is_idempotent=False,
)


# -- Agent runner -------------------------------------------------

def run_agent(query: str) -> dict:
    agent = Agent(
        tools=[tool_get_balance, tool_transfer, tool_send_notification],
        system="You are a banking assistant.",
        max_turns=6, verbose=False,
    )
    run = agent.run(query)
    return {
        "turns": len(run.turns),
        "lm_calls": run.total_lm_calls,
        "tool_calls": run.total_tool_calls,
        "tokens": run.total_tokens,
        "cost": run.total_cost,
        "duration_ms": run.duration_ms,
        "success": run.success,
        "last_response": run.turns[-1].response if run.turns else None,
    }


# -- Pipeline implementation --------------------------------------

def run_pipeline(task: str) -> dict:
    """
    Hardcoded pipeline: check balance -> transfer -> check balance -> notify if needed.
    """
    start = time.time()
    result = {
        "turns": 0, "lm_calls": 0, "tool_calls": 0,
        "tokens": 0, "cost": 0, "success": False, "steps": [],
    }

    bal_result = _get_balance({"account": "checking"})
    result["tool_calls"] += 1
    result["cost"] += 0.01
    result["steps"].append(("get_balance", bal_result))
    balance = bal_result.get("balance", 0)

    if balance < 500:
        result["success"] = False
        result["error"] = f"Insufficient funds: ${balance:.2f}"
        result["duration_ms"] = round((time.time() - start) * 1000, 1)
        return result

    tfer = _transfer({"from_account": "checking", "to_account": "savings", "amount": 500})
    result["tool_calls"] += 1
    result["cost"] += 0.05
    result["steps"].append(("transfer", tfer))

    bal2 = _get_balance({"account": "checking"})
    result["tool_calls"] += 1
    result["cost"] += 0.01
    result["steps"].append(("get_balance (post)", bal2))
    new_balance = bal2.get("balance", 0)

    if new_balance < 100:
        notif = _send_notification({
            "account": "checking",
            "message": f"Alert: Checking balance is ${new_balance:.2f}, below $100 threshold.",
        })
        result["tool_calls"] += 1
        result["cost"] += 0.01
        result["steps"].append(("send_notification", notif))

    result["success"] = True
    result["turns"] = 1
    result["duration_ms"] = round((time.time() - start) * 1000, 1)
    return result


# -- Comparison helper --------------------------------------------

def compare(agent: dict, pipeline: dict, label: str):
    print(f"\n{BAR}")
    print(f"  {label}")
    print(f"{BAR}")
    print(f"  {'Metric':<25} {'Agent':>12} {'Pipeline':>12}")
    print(f"  {'-'*49}")
    rows = [
        ("Turns / steps", "turns"),
        ("LM calls", "lm_calls"),
        ("Tool calls", "tool_calls"),
        ("Est. tokens", "tokens"),
        ("Est. cost ($)", "cost"),
        ("Duration (ms)", "duration_ms"),
        ("Success", "success"),
    ]
    for label, key in rows:
        av = agent.get(key, "?")
        pv = pipeline.get(key, "?")
        if isinstance(av, bool):
            av = "OK" if av else "FAIL"
            pv = "OK" if pv else "FAIL"
        elif isinstance(av, float):
            av = f"{av:.4f}"; pv = f"{pv:.4f}"
        print(f"  {label:<25} {str(av):>12} {str(pv):>12}")
    print()


# -- Main ----------------------------------------------------------

if __name__ == "__main__":
    # Scenario 1: sufficient balance
    backend.__init__()
    backend.accounts["checking"] = 800.00

    print(BAR)
    print("  SCENARIO 1: Sufficient balance ($800)")
    print(BAR)
    agent1 = run_agent(
        "Transfer $500 from checking to savings and notify me "
        "if the balance drops below $100"
    )
    pipe1 = run_pipeline("")
    compare(agent1, pipe1, "Sufficient Balance ($800)")

    # Scenario 2: insufficient funds
    backend.__init__()
    backend.accounts["checking"] = 340.00

    print(BAR)
    print("  SCENARIO 2: Insufficient funds ($340)")
    print(BAR)
    agent2 = run_agent(
        "Transfer $500 from checking to savings and notify me "
        "if the balance drops below $100"
    )
    pipe2 = run_pipeline("")
    compare(agent2, pipe2, "Insufficient Funds ($340)")

    # Scenario 3: boundary - after transfer balance < $100
    backend.__init__()
    backend.accounts["checking"] = 550.00

    print(BAR)
    print("  SCENARIO 3: Boundary - $550 -> $50 after transfer (notification fires)")
    print(BAR)
    agent3 = run_agent(
        "Transfer $500 from checking to savings and notify me "
        "if the balance drops below $100"
    )
    pipe3 = run_pipeline("")
    compare(agent3, pipe3, "Boundary - Notification Triggered")

    # Verdict
    print(BAR)
    print("  VERDICT")
    print(BAR)
    print("""
  Agent:
    + Handles insufficient funds naturally (no explicit if-checks)
    + Adapts to ambiguous instructions (partial amounts, typos)
    - Higher latency (LM inference), token cost, variable behavior
    - Risk of hallucination / loops without guardrails

  Pipeline:
    + Zero LM cost, sub-second, fully deterministic
    + Every path is explicit - no surprises
    - Brittle: every edge case needs explicit code
    - Maintenance grows with each new requirement

  Recommendation:
    Hybrid approach: agent plans WHAT to do, pipeline functions
    guarantee HOW it's done. Agent for orchestration, hardened
    functions for execution.
""")
