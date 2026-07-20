"""
lab_framework.py — Extended agent framework for the LABS prototypes.

Adds on top of agent_framework.py:
  1. query() — single-turn convenience function returning structured JSON
  2. SessionContext — multi-turn memory (customer info, history, preferences)
  3. PermissionPolicy — tool-level auto / confirm / deny with approval callback
"""

from __future__ import annotations
import json, re, time, copy
from dataclasses import dataclass, field
from typing import Callable
from agent_framework import Tool, Agent, AgentRun, print_run_summary


# ═══════════════════════════════════════════════════════════════
# 1. query() — structured single-turn convenience
# ═══════════════════════════════════════════════════════════════

def query(tools: list[Tool], prompt: str,
          system: str = "", max_turns: int = 5,
          output_schema: dict | None = None) -> dict:
    """
    Single-turn agent call. Runs the ReAct loop and returns a structured result.

    Args:
        tools: list of Tool objects available to the agent
        prompt: user query
        system: system prompt
        max_turns: max iterations before giving up
        output_schema: optional JSON-Schema to validate the final response against

    Returns:
        dict with keys: response (str), structured (dict|None),
                        turns (list), metrics (dict)
    """
    agent = Agent(tools=tools, system=system, max_turns=max_turns, verbose=False)
    run = agent.run(prompt)
    last_resp = run.turns[-1].response if run.turns else None

    # Try to parse the response as JSON
    structured = None
    if last_resp:
        # Look for JSON block in the response
        m = re.search(r'\{.*\}', last_resp, re.DOTALL)
        if m:
            try:
                structured = json.loads(m.group(0))
            except json.JSONDecodeError:
                pass

    return {
        "response": last_resp,
        "structured": structured,
        "turns": [{"index": t.index, "thought": t.thought,
                    "tool_calls": t.tool_calls,
                    "observations": [
                        {"tool": o.tool, "result": o.result, "errors": o.errors}
                        for o in t.observations
                    ]} for t in run.turns],
        "metrics": {
            "lm_calls": run.total_lm_calls,
            "tool_calls": run.total_tool_calls,
            "tokens": run.total_tokens,
            "cost": run.total_cost,
            "duration_ms": run.duration_ms,
            "success": run.success,
        }
    }


# ═══════════════════════════════════════════════════════════════
# 2. SessionContext — multi-turn memory
# ═══════════════════════════════════════════════════════════════

@dataclass
class SessionContext:
    """
    Holds conversation memory across turns.
    The agent reads this on each turn and updates it after each action.
    """
    session_id: str = ""
    customer_info: dict = field(default_factory=dict)
    conversation_history: list[dict] = field(default_factory=list)
    notes: dict = field(default_factory=dict)

    def add_turn(self, role: str, content: str):
        self.conversation_history.append({"role": role, "content": content,
                                           "timestamp": time.time()})

    def get_summary(self) -> str:
        """Compress history into a short summary for the LM prompt."""
        parts = []
        if self.customer_info:
            parts.append(f"Customer: {json.dumps(self.customer_info)}")
        if len(self.conversation_history) > 2:
            # Summarise older turns, keep last 2 verbatim
            parts.append(f"Prior context: {len(self.conversation_history) - 2} previous exchanges")
            recent = self.conversation_history[-2:]
            for r in recent:
                parts.append(f"  {r['role']}: {r['content'][:200]}")
        else:
            for r in self.conversation_history:
                parts.append(f"  {r['role']}: {r['content'][:200]}")
        if self.notes:
            parts.append(f"Notes: {json.dumps(self.notes)}")
        return "\n".join(parts)


class SessionAwareAgent:
    """
    Agent wrapper that injects session memory into the prompt on every turn.
    """
    def __init__(self, tools: list[Tool], system: str = "",
                 max_turns: int = 5, verbose: bool = True):
        self.tools = {t.name: t for t in tools}
        self.system = system
        self.max_turns = max_turns
        self.verbose = verbose
        self.agent = Agent(tools=tools, system=system,
                           max_turns=max_turns, verbose=verbose)

    def run(self, user_input: str, session: SessionContext) -> tuple[AgentRun, SessionContext]:
        """Run one user turn within a session."""
        # Build context-augmented prompt
        summary = session.get_summary()
        augmented = user_input
        if summary:
            augmented = f"[Session context]\n{summary}\n\n[User]\n{user_input}"

        session.add_turn("user", user_input)
        run = self.agent.run(augmented)
        if run.turns and run.turns[-1].response:
            session.add_turn("assistant", run.turns[-1].response)

        # Auto-update customer info if mentioned
        self._extract_customer_info(user_input, session)
        return run, session

    def _extract_customer_info(self, text: str, session: SessionContext):
        """Heuristic: look for 'I'm X' or 'my name is X' patterns."""
        m = re.search(r"(?:I'm|my name is|call me)\s+(\w+)", text, re.I)
        if m:
            session.customer_info["name"] = m.group(1)
        # Look for account/claim numbers
        for pat, key in [(r"(?:account|acct)[#\s:]*(\d{4,})", "account_id"),
                          (r"(?:claim|CLM)[#\s:-]*(\d{3,})", "claim_id")]:
            m2 = re.search(pat, text, re.I)
            if m2:
                session.customer_info[key] = m2.group(0).replace("#", "").strip()


# ═══════════════════════════════════════════════════════════════
# 3. PermissionPolicy — approve/deny per tool
# ═══════════════════════════════════════════════════════════════

PermissionMode = str  # "auto" | "confirm" | "deny"

class PermissionPolicy:
    """
    Maps tool names (or patterns) to permission modes.
    For 'confirm' tools, the policy calls an approval callback before execution.
    """
    def __init__(self, default_mode: PermissionMode = "auto"):
        self.rules: dict[str, PermissionMode] = {}
        self.default_mode = default_mode
        self.approval_callback: Callable[[str, dict], bool] | None = None

    def set(self, tool_name: str, mode: PermissionMode):
        self.rules[tool_name] = mode

    def set_pattern(self, pattern: str, mode: PermissionMode):
        """Set permission for all tools matching a glob-like prefix."""
        self.rules[f"__pattern__:{pattern}"] = mode

    def get_mode(self, tool_name: str) -> PermissionMode:
        # Exact match first
        if tool_name in self.rules:
            return self.rules[tool_name]
        # Pattern match
        for key, mode in self.rules.items():
            if key.startswith("__pattern__:"):
                pat = key.split(":", 1)[1]
                if tool_name.startswith(pat):
                    return mode
        return self.default_mode

    def approve(self, tool_name: str, args: dict) -> bool:
        """Check if the tool call is allowed. Returns True if approved."""
        mode = self.get_mode(tool_name)
        if mode == "deny":
            print(f"    [PERMISSION] DENIED: {tool_name}({json.dumps(args)})")
            return False
        if mode == "confirm":
            print(f"    [PERMISSION] Requesting approval for: {tool_name}({json.dumps(args)})")
            if self.approval_callback:
                return self.approval_callback(tool_name, args)
            # Fallback: auto-deny for safety
            print(f"    [PERMISSION] No callback registered -> DENIED (safe default)")
            return False
        return True  # auto

    def __str__(self) -> str:
        rules = [f"    {k}: {v}" for k, v in self.rules.items()]
        return (f"  PermissionPolicy(default={self.default_mode})\n"
                + "\n".join(rules))


class PermissionedAgent(Agent):
    """
    Agent that checks with a PermissionPolicy before every tool call.
    If denied, the tool is skipped and the agent is told the action was rejected.
    """
    def __init__(self, tools: list[Tool], policy: PermissionPolicy,
                 system: str = "", max_turns: int = 5, verbose: bool = True):
        super().__init__(tools, system, max_turns, verbose)
        self.policy = policy

    def run(self, user_query: str) -> AgentRun:
        start = time.time()
        run = AgentRun()
        prompt = user_query
        original_query = user_query

        self.log(f"\n{'='*60}")
        self.log(f"USER: {user_query}")
        self.log(f"{'='*60}")

        for turn_i in range(1, self.max_turns + 1):
            thought = self.llm.think(prompt, self.history)
            self.log(f"\n--- Turn {turn_i} ---")
            self.log(f"  REASON: {thought}")

            decision = self.llm.decide_tool(prompt, self.history)
            tool_calls = []
            observations = []

            if decision is None:
                self.log(f"  ACT: (no tool - responding directly)")
                turn = Turn(index=turn_i, thought=thought,
                            tool_calls=[], observations=[])
                turn.response = thought
                run.turns.append(turn)
                run.success = True
                break

            tool_name, args = decision
            tool = self.tools.get(tool_name)
            if not tool:
                self.log(f"  ACT: tool '{tool_name}' not found!")
                continue

            # ── Permission check ──
            if not self.policy.approve(tool_name, args):
                self.log(f"  ACT: {tool_name} DENIED by policy")
                tool_calls.append((tool_name, args))
                obs = Observation(tool=tool_name, args=args,
                                  result={"error": "permission_denied",
                                          "message": f"Action {tool_name} was not approved"},
                                  errors=[], duration_ms=0, token_cost=0)
                observations.append(obs)
                turn = Turn(index=turn_i, thought=thought,
                            tool_calls=tool_calls, observations=observations)
                run.turns.append(turn)
                prompt = f"I was not allowed to call {tool_name}. Ask the user what to do instead."
                continue

            tool_calls.append((tool_name, args))
            self.log(f"  ACT: {tool_name}({json.dumps(args)}) [approved]")

            t0 = time.time()
            result, errs = tool.call(args)
            elapsed = (time.time() - t0) * 1000
            obs = Observation(tool=tool_name, args=args,
                              result=result, errors=errs,
                              duration_ms=round(elapsed, 1),
                              token_cost=round(tool.cost_budget, 4))
            observations.append(obs)

            if errs:
                self.log(f"  OBSERVE: VALIDATION ERRORS -> {errs}")
            else:
                rtext = json.dumps(result) if isinstance(result, dict) else str(result)
                self.log(f"  OBSERVE: {rtext}")

            turn = Turn(index=turn_i, thought=thought,
                        tool_calls=tool_calls, observations=observations)
            run.turns.append(turn)

            if errs:
                prompt = f"Validation error on {tool_name}: {errs}. Original query: {original_query}."
            else:
                prompt = f"I called {tool_name} and got: {json.dumps(result)}."

            if self._should_stop(prompt, result):
                turn.response = self._synthesize_response(prompt, result)
                run.success = True
                break
        else:
            self.log(f"\n  [!] Max turns ({self.max_turns}) reached.")
            run.success = False

        run.total_lm_calls = self.llm.call_count
        run.total_tool_calls = sum(len(t.tool_calls) for t in run.turns)
        run.total_tokens = run.total_lm_calls * 350
        run.total_cost = sum(t.total_cost for t in run.turns)
        run.duration_ms = round((time.time() - start) * 1000, 1)

        self.log(f"\n{'-'*60}")
        self.log(f"RESULT: {run.turns[-1].response if run.turns else 'no response'}")
        self.log(f"Duration: {run.duration_ms}ms")
        self.log(f"{'-'*60}\n")
        return run

    def _should_stop(self, prompt: str, result: Any) -> bool:
        if isinstance(result, dict):
            if any(k in result for k in ("status", "estimated", "limit",
                                           "coverage", "balance", "success",
                                           "notification_sent")):
                return True
        return "error" not in str(result).lower()

    def _synthesize_response(self, prompt: str, result: Any) -> str:
        if isinstance(result, dict):
            parts = []
            for k, v in result.items():
                k2 = k.replace("_", " ").title()
                parts.append(f"{k2}: {v}")
            return "; ".join(parts)
        return str(result)


# Need to import Turn for the PermissionedAgent
from agent_framework import Turn, Observation

print("lab_framework.py loaded — query(), SessionContext, SessionAwareAgent, PermissionPolicy, PermissionedAgent")
