# Multi-Agent Prototypes — Setup & Run

Three production-pattern prototypes for insurance underwriting, banking audit, and logistics tracking.

## Prerequisites

- Python 3.10+
- uv (recommended) or pip

## Setup

```powershell
# Clone the repo and cd into it, then:

uv venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### requirements.txt

```
langgraph>=0.0.40
google-generativeai>=0.8.0
```

## H1 — Insurance Underwriting (LangGraph)

No API key needed — the graph is a pure state machine with no external LLM calls.

```powershell
python h1_insurance_underwriting.py
```

Expected output:
```
[collect] Processing application APP-0042
[verify] Verifying identity for Jane Doe
[assess] Computing risk tier via Gemini: age=35, health=88.0
[quote] Pricing 500000 at tier low
[issue] Policy issued — premium $4000.0

Final status: issued
Risk tier:    low
Premium:      $4000.0
Errors:       []
```

The demo also shows checkpoint resume — the second `graph.invoke(None, config)` call restarts from the last saved checkpoint (simulating crash recovery).

## H2 — Banking Audit Hook (Gemini Function Calling)

Requires a Gemini API key.

```powershell
$env:GOOGLE_API_KEY="your-actual-key-here"
python h2_banking_audit_hook.py
```

What it demonstrates:
- Three prompts are sent to Gemini: transfer $5,000 / $50,000 / delete account
- Each function call passes through `intercept_tool_call()` before execution
- The interceptor checks rules and either allows or blocks (`None`)
- All decisions are logged to the audit trail

Expected output:
```
── Transfer $5,000 ──
[Gemini] requested: transfer_funds({"to":"savings","from":"checking","amount":5000})
[AUDIT] tool=transfer_funds allowed=True reason=''
Result: The transfer of $5,000 from checking to savings has been processed successfully.

── Transfer $50,000 ──
[Gemini] requested: transfer_funds({"to":"savings","from":"checking","amount":50000})
[AUDIT] tool=transfer_funds allowed=False reason='Transfer $50,000 exceeds $10,000 limit...'
[BLOCK] Transfer $50,000 exceeds $10,000 limit without human approval.
Result: Action 'transfer_funds' was blocked — Transfer ...

── Delete account 12345 ──
[Gemini] requested: delete_account({"account_id":"12345"})
[AUDIT] tool=delete_account allowed=False reason='Tool 'delete_account' is permanently blocked.'
[BLOCK] Tool 'delete_account' is permanently blocked.
Result: Action 'delete_account' was blocked — Tool 'delete_account' is permanently blocked.

══ Full Audit Log ══
  ✅ transfer_funds — allowed
  🚫 transfer_funds — Transfer $50,000 exceeds $10,000 limit...
  🚫 delete_account — Tool 'delete_account' is permanently blocked.
```

## H3 — Logistics Tracking (Retry + Model Fallback)

No API key needed — the retry and fallback logic is pure Python (the carrier API is simulated).

```powershell
python h3_logistics_tracking.py
```

What it demonstrates:
- Each of the 6 tracking requests calls `flaky_tracking_api()` which fails ~60% of the time
- The `retry()` wrapper retries up to 3 times with exponential back-off + jitter
- After 3 consecutive failures across requests, the model falls back from `gemini-2.0-flash-001` (primary) to `gemini-2.0-flash-lite-001` (fallback)
- Fallback gets 2 more retry attempts

Expected output pattern:
```
── Tracking TRACK-001 | model=gemini-2.0-flash-001 ──
  [retry] attempt 1/3 — failed: Upstream carrier API timed out (retry in 1.2s, elapsed 0.4s)
  [retry] attempt 2/3 — OK (1.6s)
  → in_transit | model=gemini-2.0-flash-001 | cost=$0.00030

── Tracking TRACK-004 | model=gemini-2.0-flash-001 ──
  [retry] attempt 1/3 — failed: ConnectionError (retry in 0.9s...)
  [retry] attempt 3/3 — failed (4.3s)
  [fail] 3 consecutive failures (threshold=3)
  [fallback] switching gemini-2.0-flash-001 → gemini-2.0-flash-lite-001
  ...
```

## Cost Comparison

| Model | Cost / 1K tokens | Use case |
|-------|------------------|----------|
| `gemini-2.0-flash-001` | $0.00015 | Primary — fast, capable |
| `gemini-2.0-flash-lite-001` | $0.000075 | Fallback — cheaper, reliable |
