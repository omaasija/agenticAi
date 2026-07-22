"""
Shared LLM utilities for all three prototypes.
Uses litellm for multi-provider support (OpenAI, Anthropic, Gemini, Ollama, etc.).
Set one of these env vars:
  OPENAI_API_KEY          → OpenAI / compatible
  ANTHROPIC_API_KEY       → Anthropic Claude
  GEMINI_API_KEY          → Google Gemini (model: gemini/gemini-2.0-flash or gemini/gemini-2.5-pro)
  OLLAMA (no key needed)  → set OPENAI_BASE_URL=http://localhost:11434/v1
"""

import os
import json
from typing import Optional

LLM_AVAILABLE = False
LLM_MODEL = ""
LLM_REASON = ""

try:
    from litellm import completion as litellm_completion
    LLM_AVAILABLE = True

    if os.environ.get("GEMINI_API_KEY"):
        LLM_MODEL = os.environ.get("LLM_MODEL", "gemini/gemini-2.0-flash")
        LLM_REASON = f"Using Google Gemini model={LLM_MODEL}"
    elif os.environ.get("OPENAI_API_KEY"):
        LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o")
        LLM_REASON = f"Using OpenAI model={LLM_MODEL}"
    elif os.environ.get("ANTHROPIC_API_KEY"):
        LLM_MODEL = os.environ.get("LLM_MODEL", "claude-sonnet-4-20250514")
        LLM_REASON = f"Using Anthropic model={LLM_MODEL}"
    elif os.environ.get("OPENAI_BASE_URL"):
        LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
        LLM_REASON = f"Using custom endpoint model={LLM_MODEL}"
    else:
        LLM_AVAILABLE = False
        LLM_REASON = "No API key found. Set GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, or OPENAI_BASE_URL"

except ImportError:
    LLM_REASON = "litellm not installed. Run: pip install litellm"

def llm_available() -> bool:
    return LLM_AVAILABLE

def llm_reason() -> str:
    return LLM_REASON

def llm_call(system: str, prompt: str, temperature: float = 0.2) -> Optional[str]:
    if not LLM_AVAILABLE:
        return None
    try:
        from litellm import completion
        resp = completion(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
        )
        return resp.choices[0].message.content
    except Exception as e:
        print(f"  [LLM call failed: {e}]")
        return None

def extract_json(text: str) -> Optional[dict]:
    """Extract JSON from LLM response (handles markdown fences)."""
    if not text:
        return None
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        text = text.rsplit("```", 1)[0]
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return None

def llm_evaluate_evidence(query: str, chunks_text: list) -> dict:
    """LLM-based evidence evaluation with structured output."""
    system = "You are an evidence evaluation AI. Assess how well the retrieved documents answer the query."
    prompt = f"""Query: {query}

Retrieved documents:
{chr(10).join(f'- {t}' for t in chunks_text)}

Return JSON with these fields:
- coverage (0-1): fraction of query aspects covered
- topics_found (list): which aspects/topics are covered
- missing_topics (list): aspects of the query NOT covered
- contradictions (list): any contradictions between documents
- confidence (0-1): how confident you are in the answerability

Return ONLY valid JSON."""
    resp = llm_call(system, prompt)
    parsed = extract_json(resp) if resp else None
    return parsed or {
        "coverage": 0.5,
        "topics_found": [],
        "missing_topics": ["LLM unavailable — using default"],
        "contradictions": [],
        "confidence": 0.5,
    }

def llm_refine_query(original: str, missing_topics: list, eval_summary: str) -> str:
    """LLM generates a refined query to fill evidence gaps."""
    system = "You are a query refinement specialist. Generate a better search query to fill missing information."
    prompt = f"""Original query: {original}

Missing topics: {missing_topics}

Evaluation summary: {eval_summary}

Generate a single refined search query that will retrieve documents covering the missing topics.
Return ONLY the query text, no explanation."""
    resp = llm_call(system, prompt, temperature=0.3)
    return resp.strip() if resp else f"{original} {' '.join(missing_topics)}"

def llm_answer(system: str, prompt: str) -> str:
    """Generic LLM answer generation."""
    resp = llm_call(system, prompt, temperature=0.3)
    return resp.strip() if resp else "[LLM unavailable — using default answer]"
