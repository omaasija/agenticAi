"""
H3 — LOGISTICS: Retry with exponential back-off + Gemini model fallback
for a flaky external-API call inside a tracking agent.

Concepts shown:
- Retry wrapper with exponential back-off and jitter
- Two-model fallback: primary (Gemini 2.0 Flash) → fallback (Gemini 2.0 Flash-Lite)
- Automatic fallback after N consecutive failures
"""

import random
import time
from dataclasses import dataclass
from typing import Callable


# ── Retry with exponential back-off + jitter ──────────────────────────

def retry(
    fn: Callable,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
) -> tuple[bool, any, float]:
    last_exc = None
    start = time.monotonic()

    for attempt in range(1, max_retries + 1):
        try:
            result = fn()
            elapsed = time.monotonic() - start
            print(f"  [retry] attempt {attempt}/{max_retries} — OK ({elapsed:.1f}s)")
            return True, result, elapsed
        except Exception as e:
            last_exc = e
            delay = min(base_delay * (2 ** (attempt - 1)), max_delay)
            jitter = random.uniform(0, delay * 0.5)
            sleep_for = delay + jitter
            elapsed = time.monotonic() - start
            print(f"  [retry] attempt {attempt}/{max_retries} — {e} "
                  f"(retry in {sleep_for:.1f}s, elapsed {elapsed:.1f}s)")
            if attempt < max_retries:
                time.sleep(sleep_for)

    elapsed = time.monotonic() - start
    print(f"  [retry] all {max_retries} attempts failed ({elapsed:.1f}s)")
    return False, None, elapsed


# ── Simulated flaky external API ──────────────────────────────────────

call_counter = 0

def flaky_tracking_api(tracking_id: str) -> dict:
    global call_counter
    call_counter += 1
    time.sleep(random.uniform(0.3, 1.2))

    if call_counter % 5 == 0:
        return {
            "tracking_id": tracking_id,
            "status": "in_transit",
            "location": "Chicago Distribution Center",
            "estimated_delivery": "2026-07-23",
        }

    if random.random() < 0.6:
        raise ConnectionError("Upstream carrier API timed out")
    if random.random() < 0.3:
        raise ValueError("Malformed response from carrier")

    return {
        "tracking_id": tracking_id,
        "status": "in_transit",
        "location": "Chicago Distribution Center",
        "estimated_delivery": "2026-07-23",
    }


# ── Gemini model fallback strategy ────────────────────────────────────

@dataclass
class ModelConfig:
    name: str
    cost_per_1k_tokens: float
    description: str

PRIMARY     = ModelConfig("gemini-2.0-flash-001",      0.00015, "Primary — fast, capable")
FALLBACK    = ModelConfig("gemini-2.0-flash-lite-001",  0.000075, "Fallback — cheaper, reliable")

FAILURE_THRESHOLD = 3
consecutive_failures = 0
active_model = PRIMARY


def tracking_agent(tracking_id: str) -> dict:
    global consecutive_failures, active_model, call_counter

    print(f"\n── Tracking {tracking_id} | model={active_model.name} ──")

    def call_api():
        return flaky_tracking_api(tracking_id)

    success, data, elapsed = retry(call_api, max_retries=3)

    if success:
        consecutive_failures = 0
        if active_model != PRIMARY:
            print(f"  [fallback] restoring PRIMARY ({PRIMARY.name})")
            active_model = PRIMARY
        return data

    consecutive_failures += 1
    print(f"  [fail] {consecutive_failures} consecutive failures "
          f"(threshold={FAILURE_THRESHOLD})")

    if consecutive_failures >= FAILURE_THRESHOLD and active_model == PRIMARY:
        print(f"  [fallback] switching {PRIMARY.name} → {FALLBACK.name}")
        active_model = FALLBACK
        consecutive_failures = 0

        success, data, elapsed = retry(call_api, max_retries=2)
        if success:
            return data

    return {
        "tracking_id": tracking_id,
        "status": "unavailable",
        "error": "Carrier API unreachable after all retries and fallback",
        "suggested_action": "Notify customer service for manual lookup",
    }


# ── Run simulation ────────────────────────────────────────────────────

if __name__ == "__main__":
    shipments = ["TRACK-001", "TRACK-002", "TRACK-003",
                 "TRACK-004", "TRACK-005", "TRACK-006"]

    for sid in shipments:
        result = tracking_agent(sid)
        cost = active_model.cost_per_1k_tokens * 2
        print(f"  → {result['status']} | model={active_model.name} | "
              f"cost=${cost:.6f}")
        if result["status"] == "unavailable":
            print(f"  ⚠  {result.get('suggested_action', '')}")
        print()

    print(f"══ Total API calls: {call_counter}")
