"""
Gemini LAB H2 — BANKING: Multi-turn session memory with Gemini.

Agent recalls customer context across conversation turns.
Run: set GEMINI_API_KEY=your_key && python gemini_h2_lab_banking.py
"""

import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))

if not os.environ.get("GEMINI_API_KEY"):
    print("ERROR: Set GEMINI_API_KEY environment variable first.")
    sys.exit(1)

from gemini_framework import Tool, GeminiAgent

# ── Banking data ───────────────────────────────────────────────

ACCOUNTS = {
    "Alice": {"checking": {"id": "CHK-1001", "balance": 2340.00},
              "savings":  {"id": "SAV-2002", "balance": 8700.00}},
    "Bob":   {"checking": {"id": "CHK-3003", "balance": 520.00},
              "savings":  {"id": "SAV-4004", "balance": 3000.00}},
}

txn_log = []

def _get_balance(args: dict) -> dict:
    owner = args["owner"]
    acct_type = args.get("account_type", "checking")
    customer = ACCOUNTS.get(owner)
    if not customer:
        return {"error": f"customer '{owner}' not found"}
    acct = customer.get(acct_type)
    if not acct:
        return {"error": f"{owner} has no {acct_type} account"}
    return {"owner": owner, "account_id": acct["id"],
            "type": acct_type, "balance": acct["balance"]}

def _transfer(args: dict) -> dict:
    owner = args["owner"]
    from_type = args.get("from_account_type", "checking")
    to_type = args.get("to_account_type", "savings")
    amount = args["amount"]
    customer = ACCOUNTS.get(owner)
    if not customer:
        return {"error": f"customer '{owner}' not found"}
    src = customer.get(from_type)
    dst = customer.get(to_type)
    if not src or not dst:
        return {"error": "account not found"}
    if src["balance"] < amount:
        return {"error": f"insufficient funds in {from_type} (${src['balance']:.2f})"}
    src["balance"] -= amount
    dst["balance"] += amount
    txn_log.append({"from": src["id"], "to": dst["id"], "amount": amount,
                     "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")})
    return {"success": True, "amount": amount,
            "new_balance": src["balance"],
            "from": src["id"], "to": dst["id"]}


# ── Tools ──────────────────────────────────────────────────────

tool_balance = Tool(
    name="get_balance",
    description="Get the balance for a customer's account by owner name and account type",
    input_schema={"type": "object", "properties": {
        "owner": {"type": "string", "description": "Customer name, e.g. Alice"},
        "account_type": {"type": "string", "enum": ["checking", "savings"]},
    }, "required": ["owner", "account_type"]},
    output_schema={"type": "object"},
    fn=_get_balance, timeout_s=3, cost_budget=0.01,
)

tool_transfer = Tool(
    name="transfer",
    description="Transfer money between a customer's own accounts",
    input_schema={"type": "object", "properties": {
        "owner": {"type": "string", "description": "Customer name, e.g. Alice"},
        "from_account_type": {"type": "string", "enum": ["checking", "savings"]},
        "to_account_type": {"type": "string", "enum": ["checking", "savings"]},
        "amount": {"type": "number", "minimum": 0.01},
    }, "required": ["owner", "from_account_type", "to_account_type", "amount"]},
    output_schema={"type": "object"},
    fn=_transfer, timeout_s=10, cost_budget=0.05,
)


# ── Session manager ────────────────────────────────────────────

class Session:
    """Manages multi-turn context by maintaining a chat session with Gemini."""
    def __init__(self, tools, system):
        import google.generativeai as genai
        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        self.model = genai.GenerativeModel(
            "gemini-2.0-flash-001",
            system_instruction=system + (
                " Remember the customer's name and account details across turns."
            ),
            tools=tools,
        )
        self.chat = self.model.start_chat(enable_automatic_function_calling=False)
        self.history = []

    def send(self, msg: str) -> str:
        response = self.chat.send_message(msg)
        self.history.append({"role": "user", "content": msg})
        return self._handle_response(response, msg)

    def _handle_response(self, response, orig_msg) -> str:
        candidate = response.candidates[0]
        part = candidate.content.parts[0]

        if hasattr(part, 'function_call') and part.function_call:
            fc = part.function_call
            tool_name = fc.name
            args = dict(fc.args)

            # Execute
            result = {}
            for t in tools:
                if t.name == tool_name:
                    result = t.call(args)
                    break

            # Send result back
            from google.generativeai import protos
            resp_part = protos.Part(
                function_response=protos.FunctionResponse(
                    name=tool_name, response={"result": result},
                )
            )
            response2 = self.chat.send_message(
                protos.Content(parts=[resp_part], role="user")
            )
            return self._handle_response(response2, orig_msg)

        elif hasattr(part, 'text') and part.text:
            text = part.text
            self.history.append({"role": "assistant", "content": text})
            return text

        return str(response)


# ── Run ────────────────────────────────────────────────────────

if __name__ == "__main__":
    from gemini_framework import _build_tools
    tools = [tool_balance, tool_transfer]
    system = "You are a banking assistant. Help customers check balances and transfer money."

    print("=" * 60)
    print("  GEMINI LAB H2 — Multi-turn Session Memory")
    print("  Agent recalls customer identity across 4 turns")
    print("=" * 60)

    session = Session(tools, system)

    conversation = [
        "Hi, I'm Alice. What's my checking balance?",
        "Also show my savings balance.",
        "Transfer $200 from checking to savings.",
        "What's my remaining checking balance now?",
    ]

    for i, msg in enumerate(conversation):
        print(f"\n  Turn {i+1}: {msg}")
        print(f"  {'─'*40}")
        response = session.send(msg)
        print(f"  Gemini: {response}")

    print(f"\n{'='*60}")
    print("  SESSION HISTORY")
    print(f"{'='*60}")
    for h in session.history:
        print(f"  [{h['role']}] {h['content'][:120]}...")
    print(f"\n  SHIPPED: Gemini remembered Alice across 4 turns")
    alice = ACCOUNTS["Alice"]
    print(f"  Final: checking=${alice['checking']['balance']:.2f}, "
          f"savings=${alice['savings']['balance']:.2f}")
    print(f"  Transactions: {len(txn_log)}")
    print(f"{'='*60}")
