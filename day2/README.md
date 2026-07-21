# Day 2 — Multi-Agent Prototypes: Insurance, Supply Chain & Transportation

Three production-pattern prototypes demonstrating multi-agent coordination, MCP, and A2A.

---

## H1 — Insurance & Healthcare Claim Flow (LangGraph + Gemini)

Multi-agent claim processing with a supervisor and three sub-agents: **Intake**, **Adjudication**, and **Comms**.

**Requires:** Gemini API key (`YOUR_GEMINI_API_KEY` in the file)

```powershell
pip install langgraph google-generativeai
$env:GOOGLE_API_KEY="your-key"
python day2\h1_insurance_claim_flow.py
```

**Architecture:**
```
Supervisor → routes based on claim status
  ├── Intake       — validates policy, extracts diagnosis/treatment via Gemini
  ├── Adjudicate   — evaluates medical necessity, computes coverage
  └── Comms        — sends approval/denial notification to patient
```

**Expected output:**
```
[INTAKE] Processing claim CLM-2026-0842 for Jane Doe
  → Gemini extracted: {"diagnosis": "Acute lower back pain...", ...}
[ADJUDICATE] Evaluating claim CLM-2026-0842
  → Gemini adjudication: YES — medically necessary and within policy limits
[COMMS] Notifying Jane Doe about claim CLM-2026-0842
  → Dear Jane Doe, your claim CLM-2026-0842 is approved...

═══════════════════════════════════════
Claim:      CLM-2026-0842
Status:     closed
Approved:   $6760.0
═══════════════════════════════════════
```

---

## H2 — Supply Chain MCP (MCP Server + LangGraph Agent)

An inventory API exposed as an MCP server, called by a LangGraph agent.

**Requires:** `pip install mcp langgraph`

### Step 1 — Start the MCP server

```powershell
python day2\mcp_inventory_server.py
```

Keep this terminal open. The server listens on stdio for MCP protocol messages.

### Step 2 — Run the LangGraph agent (new terminal)

```powershell
python day2\h2_supply_chain_agent.py
```

**Architecture:**
```
LangGraph Agent
  ├── check(node)   → MCP call: get_inventory_level(warehouse, item)
  ├── route         → if qty < reorder_point → needs_restock
  └── restock(node) → MCP call: request_restock(warehouse, item, qty)
```

**Expected output:**
```
[MCP] get_inventory_level(warehouse='WH-CHI-01', item='Widget B')
  → {'item': 'Widget B', 'qty': 23, 'unit': 'pcs', 'reorder_point': 50}
[MCP] request_restock(qty=100, item='Widget B', wh='WH-CHI-01')
  → Restock submitted: 100x Widget B → WH-CHI-01 (ETA 48h)

════════════════════════════════
Query:  Check Widget B at Chicago warehouse and restock if needed
Status: restock_requested
════════════════════════════════
```

---

## H3 — Transportation A2A Handoff (Agent Cards + A2A Protocol)

Two agents discover each other via **Agent Cards** and perform a handoff — Planner plans a route, then hands off to Customer-Comms.

**Requires:** Gemini API key

```powershell
pip install google-generativeai
$env:GOOGLE_API_KEY="your-key"
python day2\h3_transportation_a2a.py
```

**Architecture:**
```
Agent Registry — in-process A2A directory
  ├── Agent Card: Planner (capabilities: route_planning)
  └── Agent Card: Customer-Comms (capabilities: customer_communication)

Planner ──(A2A handoff)──→ Customer-Comms
  plans route               sends SMS notification
```

**Expected output:**
```
── Agent Cards Published ──
{
  "agent_id": "planner-001",
  "name": "Route Planner",
  "capabilities": ["route_planning", "carrier_selection"],
  ...
}

═══════════════════════════════════════════════════════════
  A2A Handoff: Planner → Customer-Comms
═══════════════════════════════════════════════════════════

[REGISTRY] Registered: Route Planner (planner-001)
[REGISTRY] Registered: Customer Communications (comms-001)

[PLANNER] Received: intent=plan_shipment ...
  [PLANNER] Route plan: Preferred carrier: FedEx Ground...
  [PLANNER] Handing off to Customer Communications (comms-001)

[COMMS] Received handoff from planner-001: intent=notify_customer
  [COMMS] Notification to Alice Johnson:
  → Hi Alice! Your electronics shipment (SHP-2026-7713) is on its way...

[A2A] Handoff chain complete.
```

---

## Requirements Summary

| Prototype | Dependencies | API Key |
|-----------|-------------|---------|
| H1 | `langgraph`, `google-generativeai` | ✅ Gemini |
| H2 | `langgraph`, `mcp` | ❌ None |
| H3 | `google-generativeai` | ✅ Gemini |

```powershell
pip install langgraph google-generativeai mcp
```
