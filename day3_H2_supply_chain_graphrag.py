"""
H2 — Supply Chain GraphRAG (LLM-powered)
===========================================
Knowledge graph over supplier/parts/warehouses/products with:
  - LLM-based entity extraction from natural language queries
  - LLM-guided multi-hop traversal strategy
  - NL answer generation that explains the impact chain

Falls back to pure graph traversal if no LLM available.
"""

import networkx as nx
import numpy as np
import json
from llm_utils import llm_available, llm_reason, llm_call, extract_json, llm_answer

# ──────────────────────────────────────────────
#  Build the knowledge graph (same as before)
# ──────────────────────────────────────────────
G = nx.MultiDiGraph()

suppliers = {
    "s1": {"name": "Precision Machining Co", "location": "Detroit", "tier": 1, "risk": "medium"},
    "s2": {"name": "Global Electronics Ltd", "location": "Taipei", "tier": 1, "risk": "high"},
    "s3": {"name": "Apex Bearings Inc", "location": "Chicago", "tier": 2, "risk": "low"},
    "s4": {"name": "ChipFab Semiconductor", "location": "Hsinchu", "tier": 1, "risk": "critical"},
    "s5": {"name": "FastLogistics Trucking", "location": "Atlanta", "tier": 2, "risk": "medium"},
    "s6": {"name": "Pneumatics Direct", "location": "Houston", "tier": 2, "risk": "low"},
}
parts = {
    "p1": {"name": "Engine Block A100", "category": "powertrain", "lead_time_days": 45},
    "p2": {"name": "ECU Module X300", "category": "electronics", "lead_time_days": 60},
    "p3": {"name": "Ball Bearing 6205", "category": "mechanical", "lead_time_days": 14},
    "p4": {"name": "AI Accelerator Chip", "category": "electronics", "lead_time_days": 120},
    "p5": {"name": "Hydraulic Actuator", "category": "mechanical", "lead_time_days": 30},
    "p6": {"name": "Sensor Array LiDAR", "category": "electronics", "lead_time_days": 45},
    "p7": {"name": "Aluminum Chassis Frame", "category": "structural", "lead_time_days": 21},
    "p8": {"name": "Cooling Fan Module", "category": "thermal", "lead_time_days": 20},
}
warehouses = {
    "w1": {"name": "Central Distribution \u2014 Chicago", "region": "midwest", "capacity_pct": 72},
    "w2": {"name": "West Coast Hub \u2014 Los Angeles", "region": "west", "capacity_pct": 88},
    "w3": {"name": "East Coast DC \u2014 Newark", "region": "east", "capacity_pct": 45},
}
products = {
    "prod1": {"name": "Autonomous Forklift AF-200", "category": "material_handling", "msrp": 125000},
    "prod2": {"name": "Industrial Robot Arm RA-75", "category": "robotics", "msrp": 89000},
    "prod3": {"name": "Drone Delivery Unit DD-10", "category": "logistics", "msrp": 45000},
}

for sid, attrs in suppliers.items():
    G.add_node(sid, type="supplier", **attrs)
for pid, attrs in parts.items():
    G.add_node(pid, type="part", **attrs)
for wid, attrs in warehouses.items():
    G.add_node(wid, type="warehouse", **attrs)
for prid, attrs in products.items():
    G.add_node(prid, type="product", **attrs)

for s, p in [("s1","p1"),("s1","p5"),("s1","p7"),("s2","p2"),("s2","p4"),("s2","p6"),
             ("s3","p3"),("s3","p5"),("s4","p4"),("s6","p5"),("s6","p8")]:
    G.add_edge(s, p, relation="supplies")

for p, w in [("p1","w1"),("p2","w2"),("p3","w1"),("p3","w3"),("p4","w2"),
             ("p5","w1"),("p6","w2"),("p7","w1"),("p7","w3"),("p8","w1"),("p8","w3")]:
    G.add_edge(p, w, relation="stored_at")

for prod, part in [("prod1","p1"),("prod1","p2"),("prod1","p3"),("prod1","p5"),
                   ("prod1","p7"),("prod1","p8"),("prod2","p1"),("prod2","p5"),
                   ("prod2","p7"),("prod2","p8"),("prod3","p4"),("prod3","p6"),("prod3","p2")]:
    G.add_edge(prod, part, relation="requires")

G.add_edge("w1","w3", relation="ships_to", transit_days=3)
G.add_edge("w2","w1", relation="ships_to", transit_days=5)

print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# ──────────────────────────────────────────────
#  Node descriptions
# ──────────────────────────────────────────────
NODE_INFO = {}
for nid in G.nodes:
    a = G.nodes[nid]
    NODE_INFO[nid] = f"[{a['type']}] {a.get('name', nid)}"

# ──────────────────────────────────────────────
#  LLM: entity extraction from query
# ──────────────────────────────────────────────
def llm_extract_entities(query: str) -> list:
    """Ask LLM which graph nodes are mentioned/relevant to the query."""
    all_entities = "\n".join(f"{nid}: {NODE_INFO[nid]}" for nid in G.nodes)
    system = "You are a knowledge graph entity linker. Extract node IDs relevant to the query."
    prompt = f"""Available graph entities:
{all_entities}

Query: {query}

Return a JSON list of node IDs that are relevant to this query.
Only return IDs from the list above. Example: ["s4", "prod3"]
Return ONLY valid JSON."""
    resp = llm_call(system, prompt, temperature=0.1)
    parsed = extract_json(resp) if resp else None
    if isinstance(parsed, list):
        return [n for n in parsed if n in G]
    return []

# ──────────────────────────────────────────────
#  Graph traversal
# ──────────────────────────────────────────────
def graph_traversal(start_ids: list, max_depth: int = 2) -> set:
    """Undirected BFS from start nodes."""
    visited = set(start_ids)
    frontier = set(start_ids)
    for _ in range(max_depth):
        if not frontier:
            break
        next_f = set()
        for node in frontier:
            for nb in list(G.successors(node)) + list(G.predecessors(node)):
                if nb not in visited:
                    next_f.add(nb)
        visited.update(next_f)
        frontier = next_f
    return visited

# ──────────────────────────────────────────────
#  Toy embed (fallback)
# ──────────────────────────────────────────────
VOCAB = ["supplier", "part", "warehouse", "product", "delay", "risk", "electronics",
         "mechanical", "powertrain", "disruption", "critical", "alternative", "backup"]
def toy_embed(text):
    words = text.lower().split()
    v = np.zeros(len(VOCAB), dtype=np.float32)
    for w in words:
        for i, t in enumerate(VOCAB):
            if t in w or w in t:
                v[i] += 1.0
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v + np.random.randn(len(VOCAB)) * 0.01

def cosine(a, b):
    return float(np.dot(a, b))

def vector_rank(query, node_ids, top_k=8):
    qv = toy_embed(query)
    scored = [(cosine(qv, toy_embed(NODE_INFO.get(n, n))), n) for n in node_ids]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]

# ──────────────────────────────────────────────
#  LLM: answer generation
# ──────────────────────────────────────────────
def llm_graph_answer(query: str, ranked: list, related_nodes: set) -> str:
    """LLM generates a natural-language answer from the graph traversal results."""
    graph_context = []
    for score, nid in ranked:
        a = G.nodes[nid]
        t = a["type"]
        name = a.get("name", nid)
        if t == "product":
            req = list(G.successors(nid))
            req_names = [G.nodes[r].get("name", r) for r in req]
            graph_context.append(f"Product '{name}' requires parts: {', '.join(req_names)}")
        elif t == "supplier":
            sup = list(G.successors(nid))
            sup_names = [G.nodes[r].get("name", r) for r in sup]
            graph_context.append(f"Supplier '{name}' (risk={a.get('risk')}, tier={a.get('tier')}) supplies: {', '.join(sup_names)}")
        elif t == "part":
            sp = [p for p in G.predecessors(nid) if G.nodes[p].get("type") == "supplier"]
            pr = [p for p in G.predecessors(nid) if G.nodes[p].get("type") == "product"]
            graph_context.append(f"Part '{name}' (lead_time={a.get('lead_time_days')}d, category={a.get('category')}) supplied by {len(sp)} suppliers, used in {len(pr)} products")
        elif t == "warehouse":
            stored = list(G.predecessors(nid))
            graph_context.append(f"Warehouse '{name}' ({a.get('region')}, {a.get('capacity_pct')}% capacity) stores {len(stored)} part types")

    system = "You are a supply chain analyst. Explain the graph analysis in business terms."
    prompt = f"""Query: {query}

Graph traversal found {len(related_nodes)} related nodes.
Key relationships (ranked by relevance):
{chr(10).join(graph_context)}

Explain the business impact, the chain of relationships, and any risks or alternatives.
Structure your answer as: Impact Chain -> Criticality -> Recommendations"""
    return llm_answer(system, prompt)

# ──────────────────────────────────────────────
#  Main pipeline
# ──────────────────────────────────────────────
def graphrag_pipeline(query: str) -> dict:
    result = {"query": query, "llm_enabled": llm_available(), "steps": []}

    # Step 1: Entity extraction
    if llm_available():
        entities = llm_extract_entities(query)
        result["steps"].append({"step": "LLM entity extraction", "entities": [NODE_INFO[e] for e in entities]})
    else:
        # simple keyword fallback
        entities = [n for n in G.nodes if any(w in NODE_INFO[n].lower() for w in query.lower().split())]
        result["steps"].append({"step": "keyword entity extraction (fallback)", "entities": [NODE_INFO[e] for e in entities]})

    if not entities:
        result["answer"] = "No relevant entities found in the graph for this query."
        return result

    # Step 2: Graph traversal
    related = graph_traversal(entities, max_depth=2)
    result["steps"].append({"step": "graph traversal", "nodes_found": len(related)})

    # Step 3: Vector ranking
    ranked = vector_rank(query, related, top_k=8)
    result["steps"].append({"step": "semantic ranking",
                            "top_results": [(NODE_INFO[nid], round(s, 3)) for s, nid in ranked]})

    # Step 4: Answer generation
    if llm_available():
        answer = llm_graph_answer(query, ranked, related)
    else:
        # Fallback: structural answer
        lines = []
        for score, nid in ranked[:6]:
            a = G.nodes[nid]
            name = a.get("name", nid)
            t = a["type"]
            if t == "product":
                parts_list = [G.nodes[p].get("name", p) for p in G.successors(nid)]
                lines.append(f"Product '{name}' requires: {', '.join(parts_list)}")
            elif t == "supplier":
                parts_list = [G.nodes[p].get("name", p) for p in G.successors(nid)]
                lines.append(f"Supplier '{name}' supplies: {', '.join(parts_list)} (risk={a.get('risk')})")
            elif t == "part":
                lines.append(f"Part '{name}' ({a.get('category')}, lead={a.get('lead_time_days')}d)")
        answer = "\n".join(lines) if lines else "No answer (fallback)."

    result["answer"] = answer
    result["provider"] = f"LLM enabled: {llm_available()} | {llm_reason() if llm_available() else 'toy embeddings'}"
    return result

# ──────────────────────────────────────────────
#  Demo
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 80)
    print(f"H2 — GraphRAG  |  {'LLM-powered' if llm_available() else 'No LLM: toy fallback'}")
    print("=" * 80)
    queries = [
        "Which products are affected if ChipFab Semiconductor is disrupted?",
        "What parts are stored in the Chicago warehouse that require high-risk suppliers?",
        "Find alternative suppliers for engine block components.",
    ]
    for q in queries:
        print(f"\n{'=' * 80}")
        print(f"QUERY: {q}")
        print("=" * 80)
        result = graphrag_pipeline(q)
        for step in result["steps"]:
            print(f"\n  [{step['step']}]")
            for k, v in step.items():
                if k != "step":
                    if isinstance(v, list):
                        for item in v[:6]:
                            print(f"    {item}")
                    else:
                        print(f"    {k}: {v}")
        print(f"\n  ANSWER:\n{result['answer']}")
        print()
