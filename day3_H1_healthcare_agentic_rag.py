"""
H1 — Healthcare Agentic RAG (LLM-powered)
===========================================
Agentic retrieval loop using LLM for:
  - Evidence evaluation (coverage, contradictions, gaps)
  - Query refinement (targeted re-query when evidence is weak)
  - Answer generation (synthesis from retrieved chunks)
  - Natural-language trace (explains WHY it re-queried)

Falls back to toy implementation if no LLM available.
"""

import numpy as np
from llm_utils import (
    llm_available, llm_reason, llm_evaluate_evidence,
    llm_refine_query, llm_answer, extract_json
)

# ──────────────────────────────────────────────
#  Knowledge base (same as before, enriched)
# ──────────────────────────────────────────────
MEDICAL_KB = [
    {"id": "c01", "text": "Metformin is a first-line medication for type 2 diabetes. It reduces hepatic glucose production.",
     "topic": "treatment", "drug": "metformin", "condition": "diabetes"},
    {"id": "c02", "text": "ADA guidelines recommend metformin as initial pharmacologic therapy for type 2 diabetes, with lifestyle modification.",
     "topic": "guidelines", "drug": "metformin", "condition": "diabetes"},
    {"id": "c03", "text": "Common metformin side effects: GI upset, nausea, diarrhea. Risk of lactic acidosis in renal impairment.",
     "topic": "safety", "drug": "metformin", "condition": "diabetes"},
    {"id": "c04", "text": "GFR <30 mL/min is a contraindication for metformin. Monitor renal function annually.",
     "topic": "contraindications", "drug": "metformin", "condition": "diabetes"},
    {"id": "c05", "text": "Semaglutide (GLP-1 RA) is used as second-line or first-line in patients with ASCVD or CKD.",
     "topic": "treatment", "drug": "semaglutide", "condition": "diabetes"},
    {"id": "c06", "text": "SGLT2 inhibitors (empagliflozin, dapagliflozin) reduce HF hospitalizations and CKD progression in T2D.",
     "topic": "treatment", "drug": "sglt2", "condition": "diabetes"},
    {"id": "c07", "text": "ASCVD risk in diabetes: 10-year risk assessment using pooled cohort equations. Statin indicated if age 40-75.",
     "topic": "risk-assessment", "drug": "", "condition": "diabetes"},
    {"id": "c08", "text": "Insulin therapy is indicated when HbA1c >9% despite two oral agents, or if catabolic symptoms present.",
     "topic": "treatment", "drug": "insulin", "condition": "diabetes"},
    {"id": "c09", "text": "Tirzepatide (Mounjaro) is a dual GIP/GLP-1 receptor agonist showing superior HbA1c reduction vs semaglutide.",
     "topic": "treatment", "drug": "tirzepatide", "condition": "diabetes"},
    {"id": "c10", "text": "Annual eye exams, foot exams, and urine albumin-to-creatinine ratio monitoring are standard of care in T2D.",
     "topic": "monitoring", "drug": "", "condition": "diabetes"},
    {"id": "c11", "text": "The DASH diet and Mediterranean diet both show benefits for glycemic control and cardiovascular risk reduction.",
     "topic": "lifestyle", "drug": "", "condition": "diabetes"},
    {"id": "c12", "text": "HbA1c target is generally <7% for most non-pregnant adults with T2D, individualized based on hypoglycemia risk.",
     "topic": "guidelines", "drug": "", "condition": "diabetes"},
    {"id": "c13", "text": "Patients on SGLT2 inhibitors should be counseled about genital mycotic infections and euglycemic DKA risk.",
     "topic": "safety", "drug": "sglt2", "condition": "diabetes"},
    {"id": "c14", "text": "GLP-1 receptor agonists have cardiovascular benefit regardless of baseline HbA1c in patients with T2D and ASCVD.",
     "topic": "treatment", "drug": "glp1", "condition": "diabetes"},
    {"id": "c15", "text": "Dual therapy with metformin + SGLT2 inhibitor is recommended for patients with T2D and HF or CKD.",
     "topic": "guidelines", "drug": "sglt2", "condition": "diabetes"},
    {"id": "c16", "text": "De-intensification of therapy is appropriate for older adults with T2D who have frequent hypoglycemia or HbA1c <6.5%.",
     "topic": "guidelines", "drug": "", "condition": "diabetes", "population": "older adults"},
]

# ──────────────────────────────────────────────
#  Toy embed (fallback when LLM unavailable)
# ──────────────────────────────────────────────
VOCAB = ["metformin", "diabetes", "guideline", "sglt2", "glp1", "insulin", "hba1c",
         "kidney", "heart", "safety", "contraindication", "therapy", "monitor",
         "tirzepatide", "semaglutide", "ascvd", "lifestyle", "diet", "a1c",
         "target", "foot", "eye", "combination", "older", "adult"]

def toy_embed(text: str) -> np.ndarray:
    v = np.zeros(len(VOCAB), dtype=np.float32)
    words = text.lower().split()
    for w in words:
        for i, term in enumerate(VOCAB):
            if term in w or w in term:
                v[i] += 0.5
    for w in words:
        if w in VOCAB:
            v[VOCAB.index(w)] = 1.0
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v

def cosine(a, b):
    return float(np.dot(a, b))

def retrieve(query: str, top_k: int = 5):
    qv = toy_embed(query)
    scored = [(cosine(qv, toy_embed(c["text"])), c) for c in MEDICAL_KB]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [s[1] for s in scored[:top_k]]

# ──────────────────────────────────────────────
#  Fallback evaluation (toy)
# ──────────────────────────────────────────────
def fallback_evaluate(query: str, chunks: list) -> dict:
    query_lower = query.lower()
    topics_found = set(c["topic"] for c in chunks)
    expected = {"treatment", "guidelines", "safety", "monitoring", "contraindications", "lifestyle"}
    if "monitor" in query_lower:
        expected = {"monitoring", "guidelines", "treatment", "safety"}
    elif "drug" in query_lower or "medication" in query_lower:
        expected = {"treatment", "safety", "contraindications"}
    covered = topics_found & expected
    return {
        "coverage": round(len(covered) / len(expected), 2) if expected else 0,
        "missing_topics": list(expected - topics_found),
        "topics_found": list(topics_found),
        "contradictions": [],
        "confidence": 0.5,
    }

# ──────────────────────────────────────────────
#  Agentic loop
# ──────────────────────────────────────────────
def agentic_rag(query: str, max_rounds: int = 3) -> dict:
    trace = {"query": query, "llm_enabled": llm_available(), "rounds": []}
    current_query = query
    all_chunks = []
    provider_note = f"LLM: {llm_reason()}" if llm_available() else "No LLM — using toy embeddings"

    for round_num in range(1, max_rounds + 1):
        chunks = retrieve(current_query, top_k=5)
        all_chunks.extend(chunks)
        seen = set()
        deduped = []
        for c in all_chunks:
            if c["id"] not in seen:
                seen.add(c["id"])
                deduped.append(c)
        all_chunks = deduped

        # ── Evidence evaluation ──
        if llm_available():
            texts = [c["text"] for c in chunks]
            eval_result = llm_evaluate_evidence(query, texts)
        else:
            eval_result = fallback_evaluate(query, chunks)

        # ── Decision ──
        coverage = eval_result.get("coverage", 0)
        missing = eval_result.get("missing_topics", [])
        contradictions = eval_result.get("contradictions", [])

        if coverage >= 0.6 and not contradictions:
            decision = "generate"
            refined = None
        elif round_num >= max_rounds:
            decision = "generate_max_rounds"
            refined = None
        else:
            decision = "re-query"
            if llm_available():
                eval_summary = f"Coverage: {coverage}, Missing: {missing}, Conflicts: {contradictions}"
                refined = llm_refine_query(query, missing, eval_summary)
            else:
                refined = f"{query} {' '.join(missing[:2])}" if missing else f"{query} details"

        round_info = {
            "round": round_num,
            "query_used": current_query,
            "retrieved_ids": [c["id"] for c in chunks],
            "retrieved_topics": list(set(c["topic"] for c in chunks)),
            "coverage": coverage,
            "missing_topics": missing,
            "contradictions": contradictions,
            "decision": decision,
            "next_query": refined,
        }
        trace["rounds"].append(round_info)

        if refined is None:
            break
        current_query = refined

    # ── Final answer ──
    context_texts = [c["text"] for c in all_chunks[:10]]
    context_str = "\n".join(f"- {t}" for t in context_texts)

    if llm_available():
        system = "You are a medical AI answering clinician questions based on retrieved evidence. Be precise and cite sources."
        prompt = f"""Query: {query}

Retrieved evidence:
{context_str}

Trace (retrieval rounds):
{json.dumps(trace['rounds'], indent=2)}

Answer the question based ONLY on the evidence above. If evidence is insufficient, say so."""
        import json
        final = llm_answer(system, prompt)
    else:
        final = f"Based on {len(all_chunks)} retrieved documents:\n{context_str}"
        if trace["rounds"][-1]["coverage"] < 0.5:
            final += "\n\n[Evidence coverage below 50% — answer may be incomplete.]"

    trace["final_answer"] = final
    trace["total_chunks"] = len(all_chunks)
    trace["provider"] = provider_note
    return trace

# ──────────────────────────────────────────────
#  Demo
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import json
    print("=" * 80)
    print(f"H1 — Agentic RAG  |  {llm_reason() if llm_available() else 'No LLM: using toy fallback'}")
    print("=" * 80)

    queries = [
        "What are the standard treatment guidelines for type 2 diabetes?",
        "What medications are available and what contraindications should I check?",
        "What monitoring is recommended for older diabetic patients on medication?",
    ]

    for q in queries:
        print(f"\n{'=' * 80}")
        print(f"QUERY: {q}")
        print("=" * 80)
        result = agentic_rag(q, max_rounds=3)

        for rnd in result["rounds"]:
            print(f"\n  Round {rnd['round']}")
            print(f"    Query:      '{rnd['query_used']}'")
            print(f"    Retrieved:  {rnd['retrieved_ids']} ({rnd['retrieved_topics']})")
            print(f"    Coverage:   {rnd['coverage']}")
            if rnd['missing_topics']:
                print(f"    Missing:    {rnd['missing_topics']}")
            if rnd['contradictions']:
                print(f"    Conflicts:  {rnd['contradictions']}")
            print(f"    Decision:   {rnd['decision']}")
            if rnd['next_query']:
                print(f"    Refined:    '{rnd['next_query']}'")

        print(f"\n  FINAL ANSWER:\n{result['final_answer']}\n")
