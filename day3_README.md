# Day 3 — Agentic RAG Prototypes

Three working prototypes demonstrating production agentic-RAG patterns with optional LLM integration (Gemini / OpenAI / Anthropic).

## Files

| File | Topic | What it does |
|------|-------|-------------|
| `day3_H1_healthcare_agentic_rag.py` | **Healthcare** | Agentic retrieval loop — retrieves, evaluates evidence coverage, re-queries if incomplete, exposes full trace |
| `day3_H2_supply_chain_graphrag.py` | **Supply Chain** | Multi-hop GraphRAG over a supplier/parts/warehouse/product knowledge graph with entity extraction and traversal |
| `day3_H3_banking_permission_retrieval.py` | **Banking** | Row-level permission-aware retrieval — agent constrained to only see authorized customers' data with role-based sensitivity gating |
| `day3_llm_utils.py` | Shared | LLM provider abstraction (auto-detects Gemini/OpenAI/Anthropic), JSON extraction, evidence evaluation helpers |

## Quick Start

```bash
pip install -r requirements.txt
```

### Run without LLM (toy fallback — works immediately)

```bash
python day3_H1_healthcare_agentic_rag.py
python day3_H2_supply_chain_graphrag.py
python day3_H3_banking_permission_retrieval.py
```

### Run with LLM (Gemini / OpenAI / Anthropic)

Set ONE of these environment variables:

| Provider | Env var | Example |
|----------|---------|---------|
| Google Gemini | `GEMINI_API_KEY` | `set GEMINI_API_KEY=AIza...` |
| OpenAI | `OPENAI_API_KEY` | `set OPENAI_API_KEY=sk-...` |
| Anthropic | `ANTHROPIC_API_KEY` | `set ANTHROPIC_API_KEY=sk-ant-...` |
| Ollama (local) | `OPENAI_BASE_URL` | `set OPENAI_BASE_URL=http://localhost:11434/v1` |

Optionally set a custom model:

```bash
set LLM_MODEL=gemini/gemini-2.0-flash
```

Then run any prototype — it will use the LLM for evidence evaluation, query refinement, entity extraction, and answer generation.

## What Each Prototype Demonstrates

### H1 — Agentic RAG (Healthcare)
- Medical knowledge base of 16 diabetes-care chunks
- Plan → Retrieve → Evaluate → Refine agentic loop
- Coverage scoring, contradiction detection, missing-topic gap analysis
- Automatic re-query when evidence is insufficient (<60% coverage)
- Full trace exposed per round (what was retrieved, why it re-queried)

### H2 — GraphRAG (Supply Chain)
- 20-node knowledge graph (suppliers, parts, warehouses, products, 37 edges)
- Entity extraction from natural language queries
- BFS graph traversal + semantic vector ranking fusion
- Impact-chain answer: "Which products are affected if ChipFab is disrupted?"

### H3 — Permission-Aware Retrieval (Banking)
- 5 users across 4 roles (teller, manager, auditor, compliance)
- 18 documents across 3 customers with 3 sensitivity tiers (standard, confidential, restricted)
- Pre-retrieval ACL filter by `customer_id`
- Role-based sensitivity gating
- Post-retrieval assertion guarantee
- Security boundary enforced — teller Jane cannot see Bob's data

## Architecture Notes

All three prototypes share the same pattern:
- **No LLM**: Run on toy BOW embeddings + rule-based logic. Works immediately, good for understanding the flow.
- **With LLM**: Same pipeline but LLM handles the intelligent steps (evaluation, refinement, generation). Set one env var to switch.
- The `llm_utils.py` module auto-detects your provider and falls back gracefully if unavailable.
