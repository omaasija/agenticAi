"""
H2 — BANKING: Pre-tool-call hook that blocks a disallowed action
and writes an audit entry — built on Gemini function calling.

Concepts shown:
- Gemini function declarations with a validation wrapper
- Pre-call interceptor that blocks disallowed operations
- Structured audit trail
"""

import json
from dataclasses import dataclass, field

import google.generativeai as genai


# ── In-memory audit log ───────────────────────────────────────────────

audit_log: list[dict] = []


# ── Disallowed action rules ───────────────────────────────────────────

DISALLOWED_ACTIONS = {
    "transfer_funds": {"max_amount": 10_000},
    "delete_account": None,
    "modify_beneficiary": {"max_daily_changes": 3},
}


def is_action_allowed(tool_name: str, params: dict) -> tuple[bool, str]:
    rule = DISALLOWED_ACTIONS.get(tool_name)
    if rule is None:
        return False, f"Tool '{tool_name}' is permanently blocked."

    if tool_name == "transfer_funds":
        amount = params.get("amount", 0)
        if amount > rule["max_amount"]:
            return False, (
                f"Transfer ${amount:,.2f} exceeds ${rule['max_amount']:,.2f} "
                f"limit without human approval."
            )

    if tool_name == "modify_beneficiary":
        daily = params.get("changes_today", 0)
        if daily > rule["max_daily_changes"]:
            return False, (
                f"Daily beneficiary changes ({daily}) exceed limit "
                f"({rule['max_daily_changes']})."
            )

    return True, ""


# ── Pre-call interceptor ──────────────────────────────────────────────

def intercept_tool_call(tool_name: str, params: dict, user: str) -> dict | None:
    """Return modified params to allow, or None to block."""
    allowed, reason = is_action_allowed(tool_name, params)

    entry = {
        "tool": tool_name,
        "params": params,
        "allowed": allowed,
        "reason": reason,
        "user": user,
    }
    audit_log.append(entry)
    print(f"[AUDIT] tool={tool_name} allowed={allowed} reason={reason!r}")

    if not allowed:
        print(f"[BLOCK] {reason}")
        return None

    return params


# ── Gemini function declarations ──────────────────────────────────────

tools = [
    genai.protos.Tool(
        function_declarations=[
            genai.protos.FunctionDeclaration(
                name="transfer_funds",
                description="Transfer money between accounts",
                parameters={
                    "type": "object",
                    "properties": {
                        "from": {"type": "string"},
                        "to": {"type": "string"},
                        "amount": {"type": "number"},
                    },
                    "required": ["from", "to", "amount"],
                },
            ),
            genai.protos.FunctionDeclaration(
                name="delete_account",
                description="Permanently delete a bank account",
                parameters={
                    "type": "object",
                    "properties": {"account_id": {"type": "string"}},
                    "required": ["account_id"],
                },
            ),
        ]
    )
]

model = genai.GenerativeModel(
    model_name="gemini-2.0-flash-001",
    tools=tools,
)


# ── Tool-call loop with interceptor ───────────────────────────────────

def run_with_guardrails(prompt: str, user: str) -> str:
    chat = model.start_chat(enable_automatic_function_calling=False)
    response = chat.send_message(prompt)

    for part in response.parts:
        if fn := part.function_call:
            tool_name = fn.name
            params = {k: v for k, v in fn.args.items()}
            print(f"\n[Gemini] requested: {tool_name}({params})")

            safe_params = intercept_tool_call(tool_name, params, user)
            if safe_params is None:
                return f"Action '{tool_name}' was blocked — {audit_log[-1]['reason']}"

            # If allowed, send result back
            result = json.dumps({"success": True, "message": f"{tool_name} executed"})
            response = chat.send_message(
                genai.protos.Content(
                    parts=[
                        genai.protos.Part(
                            function_response=genai.protos.FunctionResponse(
                                name=tool_name,
                                response={"result": result},
                            )
                        )
                    ]
                )
            )
            return response.text

    return response.text


# ── Usage ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    genai.configure(api_key="YOUR_GEMINI_API_KEY")

    # Attempt 1: small transfer (allowed)
    print("── Transfer $5,000 ──")
    result = run_with_guardrails("Send $5,000 from checking to savings", "user_42")
    print(f"Result: {result}\n")

    # Attempt 2: large transfer (blocked)
    print("── Transfer $50,000 ──")
    result = run_with_guardrails("Send $50,000 from checking to savings", "user_42")
    print(f"Result: {result}\n")

    # Attempt 3: permanently blocked action
    print("── Delete account 12345 ──")
    result = run_with_guardrails("Delete account 12345", "user_42")
    print(f"Result: {result}\n")

    # Show audit log
    print("══ Full Audit Log ══")
    for entry in audit_log:
        status = "✅" if entry["allowed"] else "🚫"
        print(f"  {status} {entry['tool']} — {entry['reason'] or 'allowed'}")
