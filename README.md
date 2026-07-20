# Agent Prototypes — 6 Use Cases

Six runnable Python prototypes demonstrating agent concepts from basic loop tracing to
permissioned, safe-by-default agents.

Each prototype comes in **two flavours**:
| Variant | LLM | Dependencies | File prefix |
|---------|-----|-------------|-------------|
| Simulated | Built-in keyword-matching | None (stdlib only) | `h1_*`, `h2_*`, `h3_*` |
| Gemini | Google Gemini via API | `google-generativeai` + a key | `gemini_h1_*`, `gemini_h2_*`, `gemini_h3_*` |

## Prerequisites

- Python 3.10+
- **Simulated variants**: no external dependencies
- **Gemini variants**: `pip install google-generativeai` and a valid `GEMINI_API_KEY`

## Quick Start

```bash
cd prototypes
```

All scripts are standalone. Run any of them directly:

```bash
# Simulated (no API key needed)
python h1_logistics.py

# Gemini (requires GEMINI_API_KEY)
set GEMINI_API_KEY=your_key
python gemini_h1_logistics.py
```

---

## HANDS-ON (3 use cases)

### H1 — Logistics: Trace the Agent Loop

**File:** `h1_logistics.py`

Demonstrates every perceive → reason → act → observe turn on a shipment query.

```bash
python h1_logistics.py
```

What it does:
- User asks: *"Where is my package #SHIP-8842? When will it arrive?"*
- Agent calls `lookup_shipment`, gets real-time status
- Logs each turn's thought, tool call, args, and observation to stdout
- Outputs a step-by-step trace from the Turn objects

---

### H2 — Insurance: Two Typed Tools with JSON-Schema

**File:** `h2_insurance.py`

Defines `policy_lookup` and `claims_status` tools with strict JSON-Schema validation.

```bash
python h2_insurance.py
```

Two scenarios:
1. Valid claim `CLM-3321` — agent picks the correct tool and returns claim details
2. Malformed ID `XYZ-123` — validation rejects it with a clear error message
3. Also prints the full tool schemas (input, output, timeout, cost budget) at the end

---

### H3 — Banking: Agent vs Pipeline

**File:** `h3_banking.py`

Same task implemented two ways: ReAct agent vs hardcoded pipeline. Head-to-head metrics.

```bash
python h3_banking.py
```

Three scenarios:
1. **Sufficient balance ($800)** → both succeed; agent uses LM calls, pipeline uses tool calls
2. **Insufficient funds ($340)** → agent handles naturally; pipeline needs explicit if-check
3. **Boundary ($550 → $50)** → both succeed and trigger notification

Output includes a comparison table: turns, LM calls, tool calls, tokens, cost, duration, success.

---

## LABS (3 shipped prototypes)

### H1 Lab — Insurance: Claims Triage Agent

**File:** `h1_lab_insurance.py`

Uses `query()` (single-turn convenience) + two MCP-style tools returning structured JSON triage decisions.

```bash
python h1_lab_insurance.py
```

Processes 3 claims (`CLM-3321`, `CLM-1107`, `CLM-9876`):
- Calls `assess_claim` for severity + recommended action
- Calls `check_policy_coverage` for coverage limits
- Outputs: severity, recommended_action, estimated_payout, deductible, injuries_reported
- Also prints turn-by-turn trace and metrics per claim

---

### H2 Lab — Banking: Multi-turn Session Memory

**File:** `h2_lab_banking.py`

Agent recalls customer identity and context across 4 conversation turns without re-prompting.

```bash
python h2_lab_banking.py
```

Conversation flow:
1. *"Hi, I'm Alice. What's my checking balance?"*
2. *"Also show my savings balance."*
3. *"Transfer $200 from checking to savings."*
4. *"What's my remaining checking balance now?"*

Session state is persisted in a `SessionContext` object — history, customer info, and notes
survive across turns. Final state shows all 8 history entries and final balances.

---

### H3 Lab — Logistics: Permissioned Agent

**File:** `h3_lab_logistics.py`

Safe-by-default agent with 3-tier permission policy.

```bash
python h3_lab_logistics.py
```

Policies:
| Tool | Mode | Behavior |
|------|------|----------|
| `lookup_shipment` | `auto` | Executes immediately |
| `get_estimated_delivery` | `auto` | Executes immediately |
| `update_delivery_address` | `confirm` | Requires approval callback |
| `request_reroute` | `confirm` | Requires approval callback |
| `cancel_shipment` | `confirm` | Denied by callback |

Three scenarios:
1. Read-only lookup → auto-approved, returns shipment status
2. Address update → approval dialog shown → approved → executed
3. Cancellation → approval dialog shown → denied → agent cannot proceed

---

## Architecture

```
prototypes/
├── agent_framework.py         # Shared: Tool, Agent, SimulatedLLM, validation
├── lab_framework.py           # Extended: query(), SessionContext, PermissionPolicy
│
├── h1_logistics.py            # Hands-on (simulated): trace agent loop
├── h2_insurance.py            # Hands-on (simulated): typed tools
├── h3_banking.py              # Hands-on (simulated): agent vs pipeline
├── h1_lab_insurance.py        # Lab (simulated): claims triage
├── h2_lab_banking.py          # Lab (simulated): session memory
├── h3_lab_logistics.py        # Lab (simulated): permissioned agent
│
├── gemini_framework.py        # Shared: Gemini-powered ReAct agent
├── gemini_h1_logistics.py     # Hands-on (Gemini): trace agent loop
├── gemini_h2_insurance.py     # Hands-on (Gemini): typed tools
├── gemini_h3_banking.py       # Hands-on (Gemini): agent vs pipeline
├── gemini_h1_lab_insurance.py # Lab (Gemini): claims triage
├── gemini_h2_lab_banking.py   # Lab (Gemini): session memory
└── gemini_h3_lab_logistics.py # Lab (Gemini): permissioned agent
```

All prototypes use a **simulated LLM** (keyword-matching, no API key needed).
The `SimulatedLLM` in `agent_framework.py` makes deterministic tool choices based on
pattern matching against the prompt — this keeps prototypes self-contained and reproducible.

The **Gemini variants** (`gemini_*.py`) replace the simulated LLM with real Google Gemini
function calling. They require `pip install google-generativeai` and a `GEMINI_API_KEY`
environment variable.
