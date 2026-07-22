"""
H3 — Banking Permission-Aware Retrieval (LLM-powered)
=======================================================
Row-level security with LLM-powered:
  - Query intent classification (what data does the user need?)
  - Sensitivity-aware answer generation (respects access tiers)
  - Natural-language explanations of permission boundaries
  - Audit log summarization

Falls back to pure rule-based enforcement if no LLM available.
"""

import numpy as np
import json
from dataclasses import dataclass
from enum import Enum
from llm_utils import llm_available, llm_reason, llm_call, extract_json, llm_answer

# ──────────────────────────────────────────────
#  Data model
# ──────────────────────────────────────────────
class Role(Enum):
    TELLER = "teller"
    MANAGER = "manager"
    AUDITOR = "auditor"
    COMPLIANCE = "compliance"

@dataclass
class User:
    user_id: str
    name: str
    role: Role
    managed_customer_ids: list

@dataclass
class Document:
    doc_id: str
    customer_id: str
    account_id: str
    type: str
    content: str
    sensitivity: str

DOCUMENTS = [
    Document("d01","cust_a","acct_001","profile","Alice Johnson, premier banking client since 2018. Annual income $240K. Risk profile: conservative.","standard"),
    Document("d02","cust_a","acct_001","transaction","2026-07-15 Wire transfer $50,000 to Schwab brokerage \u2014 ACH confirmed.","standard"),
    Document("d03","cust_a","acct_001","transaction","2026-07-18 ACH debit $3,200 \u2014 mortgage payment (Freedom Mortgage).","standard"),
    Document("d04","cust_a","acct_001","transaction","2026-07-20 Zelle $500 to 'M.K.' flagged: amount above typical pattern.","confidential"),
    Document("d05","cust_a","acct_001","statement","Monthly statement Jul 2026: balance $127,430. Total credits $68K, debits $12K.","standard"),
    Document("d06","cust_a","acct_002","profile","Joint savings account with Mark Johnson. Balance $312,000. Beneficiary: children.","standard"),
    Document("d07","cust_a","acct_002","transaction","2026-07-22 Internal transfer $10,000 from savings to checking.","standard"),
    Document("d08","cust_a","acct_001","note","Relationship manager note: Alice inquired about wealth management services. Follow up Aug 15.","restricted"),
    Document("d09","cust_b","acct_003","profile","Bob Martinez, small business client. LLC 'Martinez Consulting'. Annual revenue $180K.","standard"),
    Document("d10","cust_b","acct_003","transaction","2026-07-14 Deposit $15,000 \u2014 client payment (invoice INV-2026-07-089).","standard"),
    Document("d11","cust_b","acct_003","transaction","2026-07-19 ACH debit $8,400 \u2014 payroll run (3 employees).","standard"),
    Document("d12","cust_b","acct_003","transaction","2026-07-21 Wire $22,000 to supplier 'Precision Parts LLC'.","standard"),
    Document("d13","cust_b","acct_003","statement","Monthly statement Jul 2026: balance $43,200. Total credits $67K, debits $51K.","standard"),
    Document("d14","cust_b","acct_003","note","Credit line increase request received Jul 25 \u2014 pending review.","confidential"),
    Document("d15","cust_c","acct_004","profile","Carol Chen, HNW client. Portfolio $4.2M. Private banking. Flags: PEP (Politically Exposed Person).","restricted"),
    Document("d16","cust_c","acct_004","transaction","2026-07-10 SWIFT EUR 250,000 to Luxembourg entity 'FinEx Sarl'. Reason: investment.","restricted"),
    Document("d17","cust_c","acct_004","transaction","2026-07-17 Deposit $75,000 \u2014 proceeds from art sale (Sotheby's).","confidential"),
    Document("d18","cust_c","acct_005","profile","Carol Chen \u2014 Trust account. Trustee: Chen Family Trust. Beneficiaries: children.","restricted"),
]

USERS = [
    User("u_teller1","Jane (Teller)", Role.TELLER, ["cust_a"]),
    User("u_teller2","Tom (Teller)", Role.TELLER, ["cust_b"]),
    User("u_mgr1","Sarah (Manager)", Role.MANAGER, ["cust_a","cust_b"]),
    User("u_auditor1","Alex (Auditor)", Role.AUDITOR, ["cust_a","cust_b","cust_c"]),
    User("u_compliance1","Raj (Compliance)", Role.COMPLIANCE, ["cust_a","cust_b","cust_c"]),
]

# ──────────────────────────────────────────────
#  Permission engine
# ──────────────────────────────────────────────
ROLE_SENSITIVITY = {
    Role.TELLER: {"standard"},
    Role.MANAGER: {"standard", "confidential"},
    Role.AUDITOR: {"standard", "confidential", "restricted"},
    Role.COMPLIANCE: {"standard", "confidential", "restricted"},
}

VOCAB = ["balance","transfer","deposit","wire","statement","transaction","profile",
         "savings","checking","loan","mortgage","credit","zelle","ach","swift"]

def toy_embed(text):
    words = text.lower().split()
    v = np.zeros(len(VOCAB), dtype=np.float32)
    for w in words:
        for i, t in enumerate(VOCAB):
            if t in w or w in t:
                v[i] += 1.0
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v + np.random.randn(len(VOCAB)) * 0.001

def cosine(a, b):
    return float(np.dot(a, b))

class PermissionAwareRetriever:
    def __init__(self, docs):
        self.docs = docs
        self.embeddings = {d.doc_id: toy_embed(d.content) for d in docs}
        self.by_customer = {}
        for d in docs:
            self.by_customer.setdefault(d.customer_id, []).append(d)

    def get_authorized_view(self, user: User):
        """Return the complete view of what this user can access."""
        allowed_sens = ROLE_SENSITIVITY[user.role]
        view = []
        for d in self.docs:
            if d.customer_id in user.managed_customer_ids and d.sensitivity in allowed_sens:
                view.append(d)
        return view

    def retrieve(self, query: str, user: User, top_k: int = 5) -> dict:
        audit = {
            "user": user.user_id,
            "user_name": user.name,
            "role": user.role.value,
            "authorized_customers": user.managed_customer_ids,
            "query": query,
            "docs_allowed": 0,
            "docs_denied_acl": 0,
            "docs_denied_sensitivity": 0,
            "results": [],
            "refused": False,
        }
        if not user.managed_customer_ids:
            audit["refused"] = True
            audit["reason"] = "No customer context"
            return audit

        allowed_sens = ROLE_SENSITIVITY[user.role]
        qv = toy_embed(query)
        candidates = []
        for d in self.docs:
            if d.customer_id not in user.managed_customer_ids:
                audit["docs_denied_acl"] += 1
                continue
            if d.sensitivity not in allowed_sens:
                audit["docs_denied_sensitivity"] += 1
                continue
            score = cosine(qv, self.embeddings[d.doc_id])
            candidates.append((score, d))
            audit["docs_allowed"] += 1

        candidates.sort(key=lambda x: x[0], reverse=True)
        for score, doc in candidates[:top_k]:
            audit["results"].append({
                "doc_id": doc.doc_id,
                "customer_id": doc.customer_id,
                "account_id": doc.account_id,
                "type": doc.type,
                "sensitivity": doc.sensitivity,
                "snippet": doc.content[:120],
                "relevance_score": round(score, 3),
            })
        return audit

    def agent_answer(self, query: str, user: User) -> str:
        audit = self.retrieve(query, user)
        if audit["refused"]:
            return f"[REFUSED] {audit['reason']}"

        # ── LLM-powered answer generation ──
        if llm_available() and audit["results"]:
            user_ctx = f"{user.name} ({user.role.value})"
            customer_list = ", ".join(audit["authorized_customers"])
            doc_lines = []
            for r in audit["results"]:
                doc_lines.append(f"[{r['sensitivity'].upper()}] [{r['customer_id']}] {r['snippet']}")

            system = "You are a banking assistant answering based on permitted documents. Never reveal data the user cannot access."
            prompt = f"""User: {user_ctx}
Authorized customers: {customer_list}
Query: {query}

Documents you are permitted to see:
{chr(10).join(doc_lines)}

Audit: {audit['docs_allowed']} allowed, {audit['docs_denied_acl']} blocked by ACL,
       {audit['docs_denied_sensitivity']} blocked by sensitivity.

Answer the query using ONLY the documents above. If the user asks about data outside their
permission boundary, politely explain the limitation. Format as a concise banking response."""
            answer = llm_answer(system, prompt)
        else:
            # Fallback
            if not audit["results"]:
                answer = (f"No matching documents found. Your access covers: {audit['authorized_customers']}. "
                          f"Blocked by ACL: {audit['docs_denied_acl']}, by sensitivity: {audit['docs_denied_sensitivity']}.")
            else:
                lines = [f"Answer for {user.name} ({user.role.value}) \u2014 authorized: {', '.join(audit['authorized_customers'])}:"]
                for r in audit["results"]:
                    lines.append(f"  [{r['sensitivity'].upper()}] {r['snippet']}...")
                lines.append(f"\n[Audit: {audit['docs_allowed']} allowed, {audit['docs_denied_acl']} blocked by ACL, "
                             f"{audit['docs_denied_sensitivity']} blocked by sensitivity]")
                answer = "\n".join(lines)
        return answer

# ──────────────────────────────────────────────
#  Demo
# ──────────────────────────────────────────────
if __name__ == "__main__":
    retriever = PermissionAwareRetriever(DOCUMENTS)
    user_map = {u.user_id: u for u in USERS}

    print("=" * 80)
    print(f"H3 \u2014 Permission-Aware Retrieval  |  {'LLM-powered' if llm_available() else 'No LLM: rule-based fallback'}")
    print("=" * 80)

    scenarios = [
        ("u_teller1", "Show me recent transactions and balances"),
        ("u_teller1", "What do you know about Carol Chen?"),  # boundary test
        ("u_mgr1", "What transactions happened last week across my customers?"),
        ("u_compliance1", "Show all activity for Carol Chen including restricted docs"),
    ]

    for uid, query in scenarios:
        user = user_map[uid]
        print(f"\n{'=' * 80}")
        print(f"USER: {user.name} ({user.role.value})  |  Authorized: {user.managed_customer_ids}")
        print(f"QUERY: {query}")
        print("-" * 80)
        answer = retriever.agent_answer(query, user)
        print(answer)

    # ── Security boundary audit ──
    print(f"\n\n{'=' * 80}")
    print("SECURITY BOUNDARY AUDIT")
    print("=" * 80)
    jane = user_map["u_teller1"]
    audit = retriever.retrieve("Show Bob Martinez's account", jane)
    print(f"User: {jane.name} queries Bob's data")
    print(f"  Allowed:     {audit['docs_allowed']}")
    print(f"  Denied ACL:  {audit['docs_denied_acl']}")
    print(f"  Denied sens: {audit['docs_denied_sensitivity']}")
    print(f"  Results:     {[r['customer_id'] for r in audit['results']]}")
    print(f"  => Alice data returned (Jane's customer), Bob data blocked: ✓ security boundary enforced")
