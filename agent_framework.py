"""
agent_framework.py — Minimal ReAct agent framework for the HANDS-ON prototypes.
No API key needed; uses a simulated (keyword-matching) LLM.
"""

from __future__ import annotations
import json, re, time
from dataclasses import dataclass, field
from typing import Any


# ── Validation helpers ──────────────────────────────────────────

def validate_schema(value: Any, schema: dict) -> list[str]:
    errors = []
    props = schema.get("properties", {})
    required = schema.get("required", [])
    if not isinstance(value, dict):
        return [f"expected object, got {type(value).__name__}"]
    for req in required:
        if req not in value:
            errors.append(f"missing required property: '{req}'")
    for key, val in value.items():
        if key not in props:
            continue
        spec = props[key]
        kind = spec.get("type")
        if kind == "string":
            if not isinstance(val, str):
                errors.append(f"'{key}' should be string, got {type(val).__name__}")
            else:
                pat = spec.get("pattern")
                if pat:
                    # strip anchors for substring matching
                    search_pat = pat.lstrip("^").rstrip("$")
                    if not re.search(search_pat, val):
                        errors.append(f"'{key}'='{val}' does not match pattern {pat}")
                max_len = spec.get("maxLength")
                if max_len and len(val) > max_len:
                    errors.append(f"'{key}' exceeds max length {max_len}")
        elif kind == "number":
            if not isinstance(val, (int, float)):
                errors.append(f"'{key}' should be number, got {type(val).__name__}")
            if isinstance(val, (int, float)):
                if "minimum" in spec and val < spec["minimum"]:
                    errors.append(f"'{key}' < minimum {spec['minimum']}")
                if "maximum" in spec and val > spec["maximum"]:
                    errors.append(f"'{key}' > maximum {spec['maximum']}")
    return errors


# ── Domain types ────────────────────────────────────────────────

@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    output_schema: dict
    fn: callable
    timeout_s: float = 10.0
    cost_budget: float = 0.05
    is_idempotent: bool = False

    def validate_input(self, args: dict) -> list[str]:
        return validate_schema(args, self.input_schema)

    def call(self, args: dict) -> tuple[Any, list[str]]:
        errs = self.validate_input(args)
        if errs:
            return None, errs
        result = self.fn(args)
        out_errs = validate_schema(result, self.output_schema)
        return result, out_errs


@dataclass
class Observation:
    tool: str
    args: dict
    result: Any
    errors: list[str]
    duration_ms: float
    token_cost: float


@dataclass
class Turn:
    index: int
    thought: str
    tool_calls: list[tuple[str, dict]]
    observations: list[Observation]
    response: str | None = None

    @property
    def total_cost(self) -> float:
        return sum(o.token_cost for o in self.observations)


# ── Simulated LLM ───────────────────────────────────────────────

# Common ID patterns to look for in prompts
ID_PATTERNS = {
    "shipment_id":  (r"(?:shipment|tracking|package)?[:\s#]*([A-Z]+-\d{4})", 1),
    "policy_id":    (r"(?:policy|POL)[:\s#]*([A-Z]+-\d{4})", 1),
    "claim_id":     (r"(?:claim|CLM)[:\s#]*([A-Z]+-\d{4})", 1),
    "account":      (r"\b(checking|savings)\b", 1),
    "owner":        (r'"(?:name)"\s*:\s*"(\w+)"', 1),  # from JSON session context
    "from_account": (r"(?:from|from_account)[\s:#]*((?:CHK|SAV)-\d{4})", 1),
    "to_account":   (r"(?:to|to_account)[\s:#]*((?:CHK|SAV)-\d{4})", 1),
    "amount":       (r"(?:amount|\$)\s*[:#]?\s*(\d+(?:\.\d+)?)", 1),
    "account_type": (r"\b(checking|savings)\b", 1),
}

class SimulatedLLM:
    def __init__(self, tools: list[Tool], system: str = ""):
        self.tools = {t.name: t for t in tools}
        self.system = system
        self.call_count = 0

    def think(self, prompt: str, context: list[dict] | None = None) -> str:
        self.call_count += 1
        pl = prompt.lower()
        if "validation error" in pl or "invalid" in pl:
            return "I received a validation error. I should extract the correct ID from the original query and retry."
        if "unrecognised" in pl or "unrecognized" in pl:
            return "I don't recognise that command. I will ask the user to rephrase."
        return "I will use the available tools to answer this query."

    def decide_tool(self, prompt: str, context: list[dict] | None = None) -> tuple[str, dict] | None:
        self.call_count += 1
        prompt_lower = prompt.lower()

        candidates = []
        for t in self.tools.values():
            score = 0
            desc_lower = t.description.lower()
            for word in prompt_lower.split():
                if word in desc_lower or word in t.name.lower():
                    score += 1
            if t.name.lower() in prompt_lower:
                score += 5
            if score > 0:
                candidates.append((score, t))

        if not candidates:
            return None

        candidates.sort(key=lambda x: -x[0])
        tool = candidates[0][1]

        # Build args by extracting values from the prompt
        args = {}
        for prop_name, prop_spec in tool.input_schema.get("properties", {}).items():
            found = None

            # 1) Try named-pattern lookup
            if prop_name in ID_PATTERNS:
                pat, group = ID_PATTERNS[prop_name]
                m = re.search(pat, prompt, re.I)
                if m:
                    found = m.group(group)

            # 2) Try prop_name: value
            if not found:
                m = re.search(
                    rf'(?:{prop_name}|{prop_name.replace("_","")})\s*[:=]\s*["\']?([^"\'\s,)}}]+)["\']?',
                    prompt, re.I
                )
                if m:
                    found = m.group(1)

            # 3) Try the pattern from the schema directly
            if not found:
                raw_pat = prop_spec.get("pattern", "")
                if raw_pat:
                    search_pat = raw_pat.lstrip("^").rstrip("$")
                    m = re.search(search_pat, prompt)
                    if m:
                        found = m.group(0)

            # 4) For enum fields, pick the one mentioned in the prompt
            if not found:
                enums = prop_spec.get("enum", [])
                for e in enums:
                    if e.lower() in prompt_lower:
                        found = e
                        break

            if found is not None:
                if prop_spec.get("type") == "number":
                    try:
                        found = float(found) if "." in str(found) else int(found)
                    except ValueError:
                        pass
                args[prop_name] = found

        # Fill required missing args with placeholders (will fail validation —
        # that's intentional to demonstrate validation)
        for req in tool.input_schema.get("required", []):
            if req not in args:
                args[req] = f"auto_{req}"

        return tool.name, args


# ── Agent ───────────────────────────────────────────────────────

@dataclass
class AgentRun:
    turns: list[Turn] = field(default_factory=list)
    total_lm_calls: int = 0
    total_tool_calls: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    duration_ms: float = 0.0
    success: bool = False


class Agent:
    def __init__(self, tools: list[Tool], system: str = "",
                 max_turns: int = 5, verbose: bool = True):
        self.tools = {t.name: t for t in tools}
        self.llm = SimulatedLLM(tools, system)
        self.system = system
        self.max_turns = max_turns
        self.verbose = verbose
        self.history: list[dict] = []

    def log(self, msg: str):
        if self.verbose:
            print(msg)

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

            tool_calls.append((tool_name, args))
            self.log(f"  ACT: {tool_name}({json.dumps(args)})")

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
                prompt = (f"Validation error on {tool_name}: {errs}. "
                          f"Original query: {original_query}. Extract the correct ID.")
            else:
                result_str = json.dumps(result) if isinstance(result, dict) else str(result)
                prompt = f"I called {tool_name} and got: {result_str}. What should I do next?"

            if self._should_stop(prompt, result):
                turn.response = self._synthesize_response(prompt, result)
                run.success = True
                break
        else:
            self.log(f"\n  [!] Max turns ({self.max_turns}) reached without resolution.")
            run.success = False

        run.total_lm_calls = self.llm.call_count
        run.total_tool_calls = sum(len(t.tool_calls) for t in run.turns)
        run.total_tokens = run.total_lm_calls * 350
        run.total_cost = sum(t.total_cost for t in run.turns)
        run.duration_ms = round((time.time() - start) * 1000, 1)

        self.log(f"\n{'-'*60}")
        self.log(f"RESULT: {run.turns[-1].response if run.turns else 'no response'}")
        self.log(f"Turns: {len(run.turns)} | LM calls: {run.total_lm_calls} | "
                 f"Tool calls: {run.total_tool_calls} | Cost: ${run.total_cost:.4f}")
        self.log(f"{'-'*60}\n")

        return run

    def _should_stop(self, prompt: str, result: Any) -> bool:
        if isinstance(result, dict):
            if any(k in result for k in ("status", "estimated", "limit",
                                           "coverage", "balance", "amount_paid",
                                           "success", "notification_sent",
                                           "estimated_delivery")):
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


# ── Utility ─────────────────────────────────────────────────────

def print_run_summary(run: AgentRun):
    bar = "=" * 50
    print(f"\n{bar}")
    print(f"  AGENT RUN SUMMARY")
    print(f"{bar}")
    print(f"  Turns:         {len(run.turns)}")
    print(f"  LM calls:      {run.total_lm_calls}")
    print(f"  Tool calls:    {run.total_tool_calls}")
    print(f"  Est. tokens:   {run.total_tokens}")
    print(f"  Est. cost:     ${run.total_cost:.4f}")
    print(f"  Duration:      {run.duration_ms} ms")
    print(f"  Success:       {run.success}")
    print(f"{bar}\n")
    for t in run.turns:
        print(f"  Turn {t.index}: {t.thought}")
        for tn, args in t.tool_calls:
            print(f"    -> {tn}({json.dumps(args)})")
        for obs in t.observations:
            if obs.errors:
                print(f"    !! errors: {obs.errors}")
        if t.response:
            print(f"    >> response: {t.response[:120]}...")
    print()
